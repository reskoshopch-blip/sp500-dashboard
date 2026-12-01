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
    TF("5m", "5 Min", 12, 12, "1 Std", 60, 288),
    TF("15m", "15 Min", 40, 16, "4 Std", 120, 288),
    TF("1h", "1 Std", 180, 24, "1 Tag", 60, 240),
    TF("4h", "4 Std", 700, 18, "3 Tage", 300, 240),
    TF("1d", "1 Tag", 2600, 7, "1 Woche", 900, 365),
]}

FEATURES = ["r1", "r5", "r20", "ema20_d", "ema50_d", "ema200_d", "ema50_slope", "rsi", "cvd5", "cvd20",
            "absorption", "range_pos", "vol_z", "atr_pct", "regime",
            "stoch_rsi", "macd_h", "bb_pct", "bb_width", "vwap_d", "obv_slope", "div_bear", "div_bull",
            "sweep_hi", "sweep_lo", "wick_up", "wick_dn", "umr", "umr_age"]
RSI_HI, RSI_LO = 70, 30
DIV_LOOK = 30           # Kerzen zurück für Divergenzen und Sweeps


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


UMR_LOOKBACK, UMR_THRESHOLD = 20, 1.5


def momentum_regime(d: pd.DataFrame, lookback: int = UMR_LOOKBACK,
                    threshold: float = UMR_THRESHOLD) -> tuple[pd.Series, pd.Series]:
    """Universal Momentum Regime Detector v2.3 (Jonas' TradingView-Indikator), 1:1 nachgebaut.
    Bewegung = True Range; hohe Dynamik = TR > SMA(TR[1], lookback) × threshold. Ein Regime-Wechsel passiert nur
    bei hoher Dynamik und einer Richtungskerze (Schluss über Eröffnung und über Vorschluss bzw. umgekehrt), deren
    Richtung vom aktuellen Regime abweicht. Rückgabe: Regime (1 grün, -1 rot, 0 noch keins) und Wechsel-Kerzen (gelb)."""
    h, l, c, o = (d[k].to_numpy(float) for k in ("high", "low", "close", "open"))
    pc = np.r_[np.nan, c[:-1]]
    tr = np.where(np.isnan(pc), h - l, np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)]))
    avg = pd.Series(tr).shift(1).rolling(lookback).mean().to_numpy()
    high_mom = ~np.isnan(avg) & (tr > avg * threshold)
    direction = np.where((c > o) & (c > pc), 1, np.where((c < o) & (c < pc), -1, 0))
    regime = np.zeros(len(c), dtype=int)
    change = np.zeros(len(c), dtype=bool)
    cur = 0
    for i in range(len(c)):
        if high_mom[i] and direction[i] != 0 and direction[i] != cur:
            cur = int(direction[i])
            change[i] = True
        regime[i] = cur
    return pd.Series(regime, index=d.index), pd.Series(change, index=d.index)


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
    # ── zusätzliche Indikatoren ──
    r_ = d["rsi"]
    lo14, hi14 = r_.rolling(14).min(), r_.rolling(14).max()
    d["stoch_rsi"] = ((r_ - lo14) / (hi14 - lo14).replace(0, np.nan)).fillna(0.5)
    macd = ema(c, 12) - ema(c, 26)
    d["macd_h"] = (macd - ema(macd, 9)) / c
    mid, sd = c.rolling(20).mean(), c.rolling(20).std()
    d["bb_pct"] = (c - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)
    d["bb_width"] = 4 * sd / mid
    if "ts" in d:                       # VWAP täglich verankert (auf 1d: 20-Kerzen-VWAP)
        typ = (d["high"] + d["low"] + c) / 3
        day = pd.to_datetime(d["ts"]).dt.floor("D")
        if len(day) > 1 and day.nunique() == len(day):
            vw = (typ * qv).rolling(20).sum() / qv.rolling(20).sum()
        else:
            vw = (typ * qv).groupby(day).cumsum() / qv.groupby(day).cumsum()
        d["vwap"] = vw
        d["vwap_d"] = c / vw - 1
    else:
        d["vwap"], d["vwap_d"] = np.nan, 0.0
    obv = (np.sign(c.diff()).fillna(0) * qv.fillna(0)).cumsum()
    d["obv_slope"] = (obv - obv.shift(10)) / qv.rolling(10).sum()
    # Divergenzen: neues Hoch/Tief im Preis, RSI aber schwächer als beim letzten Extrem (nur Vergangenheit)
    prev_hi = d["high"].shift(5).rolling(DIV_LOOK - 5).max()
    prev_lo = d["low"].shift(5).rolling(DIV_LOOK - 5).min()
    prev_rsi_hi = r_.shift(5).rolling(DIV_LOOK - 5).max()
    prev_rsi_lo = r_.shift(5).rolling(DIV_LOOK - 5).min()
    d["div_bear"] = ((d["high"] >= prev_hi) & (r_ < prev_rsi_hi - 3) & (prev_rsi_hi > 65)).astype(float)
    d["div_bull"] = ((d["low"] <= prev_lo) & (r_ > prev_rsi_lo + 3) & (prev_rsi_lo < 35)).astype(float)
    # Liquiditäts-Sweep: über das 20-Kerzen-Hoch gestochen, aber darunter geschlossen (bzw. umgekehrt)
    h20, l20 = d["high"].shift(1).rolling(20).max(), d["low"].shift(1).rolling(20).min()
    d["sweep_hi"] = ((d["high"] > h20) & (c < h20)).astype(float)
    d["sweep_lo"] = ((d["low"] < l20) & (c > l20)).astype(float)
    rng_ = (d["high"] - d["low"]).replace(0, np.nan)
    d["wick_up"] = ((d["high"] - d[["open", "close"]].max(axis=1)) / rng_).fillna(0)
    d["wick_dn"] = ((d[["open", "close"]].min(axis=1) - d["low"]) / rng_).fillna(0)
    e20_up = d["ema20"] > d["ema20"].shift(3)
    d["regime"] = np.select([(c > d["ema20"]) & (d["ema20"] > d["ema50"]) & e20_up,
                             (c < d["ema20"]) & (d["ema20"] < d["ema50"]) & ~e20_up], [1, -1], 0)
    umr, umr_ch = momentum_regime(d)
    d["umr"] = umr.astype(float)
    d["umr_change"] = umr_ch
    d["umr_age"] = umr.groupby((umr != umr.shift()).cumsum()).cumcount().clip(upper=50).astype(float)
    return d


SETUPS = {
    # name: (Richtung, Beschreibung)
    "short_rsi": ("Short", "RSI fällt von über 70 zurück (Überkauft-Abkühlung)"),
    "short_div": ("Short", "Bärische RSI-Divergenz (neues Hoch, RSI schwächer)"),
    "short_sweep": ("Short", "Sweep über das 20-Kerzen-Hoch, Schluss darunter, RSI > 60"),
    "short_aplus": ("Short", "A+ Short: Divergenz oder Sweep + RSI war > 65 + Spot-CVD negativ"),
    "short_umr": ("Short", "Momentum-Regime kippt auf Rot (Universal Momentum Regime)"),
    "short_entry": ("Short", "Dein Entry-Modell: Sweep über ein Hoch, dann Regime-Wechsel auf Rot"),
    "long_rsi": ("Long", "RSI steigt von unter 30 zurück (Überverkauft-Erholung)"),
    "long_div": ("Long", "Bullische RSI-Divergenz (neues Tief, RSI stärker)"),
    "long_sweep": ("Long", "Sweep unter das 20-Kerzen-Tief, Schluss darüber, RSI < 40"),
    "long_aplus": ("Long", "A+ Long: Divergenz oder Sweep + RSI war < 35 + Spot-CVD positiv"),
    "long_umr": ("Long", "Momentum-Regime kippt auf Grün (Universal Momentum Regime)"),
    "long_entry": ("Long", "Dein Entry-Modell: Sweep unter ein Tief, dann Regime-Wechsel auf Grün"),
    "long_entry_trend": ("Long", "Dein Entry-Modell + Trendfilter (Kurs über EMA 200)"),
    "short_entry_trend": ("Short", "Dein Entry-Modell + Trendfilter (Kurs unter EMA 200)"),
}


def setups(d: pd.DataFrame) -> pd.DataFrame:
    """Setup-Signale je Kerze (bool), nur aus abgeschlossener Vergangenheit."""
    r_ = d["rsi"]
    s = pd.DataFrame(index=d.index)
    s["short_rsi"] = (r_.shift(1) > RSI_HI) & (r_ <= RSI_HI)
    s["short_div"] = d["div_bear"] > 0
    s["short_sweep"] = (d["sweep_hi"] > 0) & (r_ > 60)
    hot = r_.rolling(5).max() > 65
    s["short_aplus"] = (s["short_div"] | s["short_sweep"]) & hot & (d["cvd5"] < 0)
    s["long_rsi"] = (r_.shift(1) < RSI_LO) & (r_ >= RSI_LO)
    s["long_div"] = d["div_bull"] > 0
    s["long_sweep"] = (d["sweep_lo"] > 0) & (r_ < 40)
    cold = r_.rolling(5).min() < 35
    s["long_aplus"] = (s["long_div"] | s["long_sweep"]) & cold & (d["cvd5"] > 0)
    if "umr" in d:
        to_bull = d["umr_change"].astype(bool) & (d["umr"] == 1)
        to_bear = d["umr_change"].astype(bool) & (d["umr"] == -1)
        s["long_umr"], s["short_umr"] = to_bull, to_bear
        swept_lo = (d["sweep_lo"] > 0).rolling(8, min_periods=1).max().astype(bool)   # Sweep in den letzten 8 Kerzen
        swept_hi = (d["sweep_hi"] > 0).rolling(8, min_periods=1).max().astype(bool)
        s["long_entry"], s["short_entry"] = to_bull & swept_lo, to_bear & swept_hi
        up = d["close"] > d["ema200"]
        s["long_entry_trend"], s["short_entry_trend"] = s["long_entry"] & up, s["short_entry"] & ~up
    return s.fillna(False)


def setup_stats(d: pd.DataFrame, horizon: int) -> list[dict]:
    """Was passierte nach jedem Setup? Treffer = Kurs nach `horizon` Kerzen in Setup-Richtung, dazu Ø Bewegung und
    das Verhältnis von bester zu schlechtester Zwischenbewegung (MFE/MAE) im Vergleich zu jeder beliebigen Kerze."""
    c = d["close"]
    fwd = c.shift(-horizon) / c - 1
    fmax = d["high"][::-1].rolling(horizon, min_periods=1).max()[::-1].shift(-1) / c - 1
    fmin = d["low"][::-1].rolling(horizon, min_periods=1).min()[::-1].shift(-1) / c - 1
    ok = fwd.notna()
    base_up = float((fwd[ok] > 0).mean()) if ok.any() else np.nan
    st_ = setups(d)
    rows = []
    for k, (side, desc) in SETUPS.items():
        m = st_[k] & ok
        # Signale innerhalb eines Horizonts zählen als eine Episode (sonst wirkt eine einzige Bewegung wie viele)
        pos = np.flatnonzero(m.to_numpy())
        keep, last_ = [], -10**9
        for i in pos:
            if i - last_ >= horizon:
                keep.append(i)
                last_ = i
        m = pd.Series(False, index=m.index)
        m.iloc[keep] = True
        n = int(m.sum())
        sign = -1 if side == "Short" else 1
        if n:
            hit = float(((fwd[m] * sign) > 0).mean())
            avg = float((fwd[m] * sign).mean())
            mfe = (-fmin[m] if side == "Short" else fmax[m]).mean()
            mae = (fmax[m] if side == "Short" else -fmin[m]).mean()
            ratio = float(mfe / mae) if mae and mae > 0 else np.nan
        else:
            hit = avg = ratio = np.nan
        base = (1 - base_up) if side == "Short" else base_up
        need = max(0.05, 2 * np.sqrt(base * (1 - base) / n)) if n else 1.0   # ~2 Standardfehler
        rows.append({"key": k, "Setup": desc, "Richtung": side, "Signale": n, "Treffer": hit, "Basis": base,
                     "Ø Bewegung": avg, "Chance/Risiko": ratio,
                     "Vorteil": bool(n >= 20 and hit == hit and hit >= base + need)})
    return rows


def active_setups(d: pd.DataFrame, bars: int = 3) -> list[str]:
    st_ = setups(d).tail(bars)
    return [k for k in SETUPS if st_[k].any()]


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
        ("Stoch-RSI", row["stoch_rsi"], lambda v: v < 0.2, lambda v: v > 0.8, f"{row['stoch_rsi'] * 100:.0f}"),
        ("MACD-Histogramm", row["macd_h"], lambda v: v > 0, lambda v: v < 0, f"{row['macd_h'] * 1e4:+.1f} bp"),
        ("Bollinger %B", row["bb_pct"], lambda v: v < 0.05, lambda v: v > 0.95, f"{row['bb_pct'] * 100:.0f} %"),
        ("Preis vs. VWAP", row["vwap_d"], lambda v: v > 0, lambda v: v < 0, f"{row['vwap_d'] * 100:+.2f} %"),
        ("OBV-Trend (10 Kerzen)", row["obv_slope"], lambda v: v > 0.1, lambda v: v < -0.1,
         f"{row['obv_slope']:+.2f}"),
        ("RSI-Divergenz", row["div_bull"] - row["div_bear"], lambda v: v > 0, lambda v: v < 0,
         "bullisch" if row["div_bull"] else ("bärisch" if row["div_bear"] else "keine")),
        ("Liquiditäts-Sweep", row["sweep_lo"] - row["sweep_hi"], lambda v: v > 0, lambda v: v < 0,
         "unter Tief" if row["sweep_lo"] else ("über Hoch" if row["sweep_hi"] else "keiner")),
        ("Momentum-Regime (TV-Indikator)", row.get("umr", 0), lambda v: v > 0, lambda v: v < 0,
         {1: "grün", -1: "rot"}.get(int(row.get("umr", 0)), "–") + (" · neu" if row.get("umr_change") else "")
         + f" ({int(row.get('umr_age', 0))} K.)"),
    ]
    return [{"Indikator": n, "Wert": txt, "Zustand": st(v, b, s)} for n, v, b, s, txt in items]


def range_forecast(d: pd.DataFrame, horizon: int) -> dict:
    """Erwartete Schwankungsbreite über den Horizont (die ist – anders als die Richtung – gut vorhersagbar).
    Test: Rangkorrelation heutige Vola ↔ Vola der nächsten `horizon` Kerzen und Trefferquote der ±1σ-Spanne."""
    r = np.log(d["close"]).diff()
    vol = r.rolling(20).std()
    exp_move = vol * np.sqrt(horizon)
    fwd = np.log(d["close"].shift(-horizon) / d["close"])
    fvol = r[::-1].rolling(horizon).std()[::-1].shift(-1)
    m = vol.notna() & fvol.notna()
    corr = float(vol[m].corr(fvol[m], method="spearman")) if m.sum() > 50 else np.nan
    k = exp_move.notna() & fwd.notna()
    inside = float((fwd[k].abs() <= exp_move[k]).mean()) if k.sum() > 50 else np.nan
    last = float(exp_move.dropna().iloc[-1]) if exp_move.notna().any() else np.nan
    return {"exp_move": last, "vol_corr": corr, "inside_1s": inside}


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
    st_ = setups(d)
    for k in SETUPS:
        d[f"s_{k}"] = st_[k]
    return {"tf": tf, "frame": d, "last": last, "prob": prob, "label": label(prob), "eval": ev,
            "range": range_forecast(closed, tf.horizon),
            "trades": simulate_trades(closed, tf.horizon, 2.0) + simulate_trades(closed, tf.horizon, 3.0),
            "checks": checklist(last), "coefs": coefs, "setup_stats": setup_stats(closed, tf.horizon),
            "active": active_setups(closed)}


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


def signal_outcomes(full: pd.DataFrame, past: pd.DataFrame, horizon: int, view_bars: int) -> pd.DataFrame:
    """Alle Setups im sichtbaren Ausschnitt (nur Vergangenheit) mit ihrem Ergebnis nach `horizon` Kerzen.
    Das Ergebnis stammt aus den späteren Kerzen in `full` – im Replay ist das «die Zukunft» von damals."""
    st_ = setups(past).tail(view_bars)
    c = full.set_index("ts")["close"]
    hi = full.set_index("ts")["high"]
    lo = full.set_index("ts")["low"]
    pos = {t: i for i, t in enumerate(c.index)}
    rows = []
    for ts, row in st_.iterrows():
        keys = [k for k in SETUPS if row[k]]
        if not keys:
            continue
        t0 = past.loc[ts, "ts"]
        i = pos.get(t0)
        if i is None:
            continue
        k = next((x for x in keys if x.endswith("entry")), next((x for x in keys if x.endswith("aplus")), keys[0]))
        side = SETUPS[k][0]
        sign = -1 if side == "Short" else 1
        j = i + horizon
        if j < len(c):
            ret = (c.iloc[j] / c.iloc[i] - 1) * sign
            seg_hi, seg_lo = hi.iloc[i + 1:j + 1].max(), lo.iloc[i + 1:j + 1].min()
            best = (seg_lo / c.iloc[i] - 1) * -1 if side == "Short" else seg_hi / c.iloc[i] - 1
            worst = (seg_hi / c.iloc[i] - 1) if side == "Short" else -(seg_lo / c.iloc[i] - 1)
            res = "✅" if ret > 0 else "❌"
        else:
            ret = best = worst = np.nan
            res = "⏳ offen"
        rows.append({"Zeit": t0, "Richtung": ("🔴 " if side == "Short" else "🟢 ") + side,
                     "Setup": SETUPS[k][1], "Kurs": float(c.iloc[i]), "Ergebnis": res,
                     "Nach Horizont": ret, "Beste Bewegung": best, "Schlimmste Gegenbewegung": worst})
    return pd.DataFrame(rows)


SIM_SETUPS = ["long_entry", "short_entry", "long_entry_trend", "short_entry_trend", "long_umr", "short_umr", "long_aplus", "short_aplus", "long_sweep",
              "short_sweep", "short_div", "long_div"]


def simulate_trades(d: pd.DataFrame, horizon: int, rr: float = 2.0, swing: int = 8,
                    keys: list[str] | None = None) -> list[dict]:
    """Echte Trade-Simulation je Setup: Einstieg zum Schluss der Signalkerze, SL hinter dem Extrem der letzten
    `swing` Kerzen (beim Entry-Modell = hinter dem Sweep), TP bei `rr` × Risiko. Kerze für Kerze vorwärts; trifft
    eine Kerze SL und TP, zählt (vorsichtig) der SL. Nach 3 × Horizont ohne Treffer: Ausstieg zum Schluss.
    Immer nur ein Trade gleichzeitig je Setup. Ergebnis in R (ohne Gebühren)."""
    st_ = setups(d)
    hi, lo, cl = d["high"].to_numpy(float), d["low"].to_numpy(float), d["close"].to_numpy(float)
    n = len(d)
    max_hold = max(3 * horizon, 6)
    out = []
    for k in keys or SIM_SETUPS:
        if k not in st_:
            continue
        side = SETUPS[k][0]
        sig = st_[k].to_numpy(bool)
        rs, busy_until = [], -1
        for i in np.flatnonzero(sig):
            if i <= busy_until or i < swing or i >= n - 1:
                continue
            e = cl[i]
            if side == "Long":
                sl = lo[i - swing + 1:i + 1].min() * 0.9995
                risk = e - sl
                tp = e + rr * risk
            else:
                sl = hi[i - swing + 1:i + 1].max() * 1.0005
                risk = sl - e
                tp = e - rr * risk
            if risk <= e * 0.0005:          # SL praktisch am Einstieg → nicht handelbar
                continue
            r, j = None, i
            for j in range(i + 1, min(n, i + 1 + max_hold)):
                hit_sl = lo[j] <= sl if side == "Long" else hi[j] >= sl
                hit_tp = hi[j] >= tp if side == "Long" else lo[j] <= tp
                if hit_sl:
                    r = -1.0
                    break
                if hit_tp:
                    r = rr
                    break
            if r is None:
                if j >= n - 1 and j < i + max_hold:
                    continue            # noch offen
                r = ((cl[j] - e) if side == "Long" else (e - cl[j])) / risk
            rs.append(r)
            busy_until = j
        a = np.array(rs)
        wins, losses = a[a > 0].sum(), -a[a < 0].sum()
        out.append({"key": k, "Setup": SETUPS[k][1], "Richtung": side, "RR": rr, "Trades": len(a),
                    "Winrate": float((a > 0).mean()) if len(a) else np.nan,
                    "Ø R": float(a.mean()) if len(a) else np.nan,
                    "Profit-Faktor": float(wins / losses) if losses > 0 else (np.inf if wins > 0 else np.nan),
                    "Summe R": float(a.sum()) if len(a) else 0.0})
    return out
