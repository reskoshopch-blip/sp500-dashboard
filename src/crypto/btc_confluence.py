"""BTC: nur die besten Boden-Signale – Konfluenz-Score statt ML.

Getestet (Tagesdaten seit 2018, Walk-Forward 2021–2026): Ein gelerntes Modell (Logistische Regression bzw.
Gradient Boosting) auf Fear & Greed, Funding, CVD, Rückgang, MA200, RSI, Vola fand Böden und Tops NICHT besser als
Zufall (AUC ≈ 0,5) – die Muster ändern sich von Zyklus zu Zyklus. Robuster ist ein fester Konfluenz-Score:

Boden-Score 0–6 (je 1 Punkt): Fear & Greed < 20 · Funding 7 Tage < 0 · ≥ 30 % unter dem Jahreshoch ·
Spot-CVD 14 Tage positiv · RSI < 35 · Kurs > 10 % unter MA200.
→ ab 4 Punkten «bestes Boden-Signal», ab 5 «sehr stark».

Top-Hitze 0–6: Fear & Greed > 75 · Funding in den obersten 10 % · > 40 % über MA200 · RSI > 75 ·
Spot-CVD 14 Tage negativ · > 150 % über dem Jahrestief. Hinweis: Hohe Hitze war historisch KEIN Short-Signal
(BTC stieg danach meist weiter) – nur als «nicht neu kaufen, Stops nachziehen» verwenden.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BEST, STRONG = 4, 5


def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    g = s.diff()
    up = g.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-g.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _pr(s: pd.Series, w: int = 365, mp: int = 120) -> pd.Series:
    return s.rolling(w, min_periods=mp).apply(lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)


def features(d: pd.DataFrame) -> pd.DataFrame:
    c = d["close"]
    f = pd.DataFrame(index=d.index)
    f["fg"] = d["fg"]
    f["fund7"] = d["funding"].rolling(7, min_periods=5).mean()
    f["fund_pr"] = _pr(f["fund7"])
    dz = d["delta"] / d["delta"].rolling(90, min_periods=30).std()
    f["cvd14z"] = dz.rolling(14, min_periods=10).sum() / np.sqrt(14)
    f["dd365"] = c / c.rolling(365, min_periods=60).max() - 1
    f["up365"] = c / c.rolling(365, min_periods=60).min() - 1
    f["ma200"] = c / c.rolling(200, min_periods=150).mean() - 1
    f["rsi"] = _rsi(c)
    return f


def conditions(f: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    b = pd.DataFrame({
        "Angst (F&G < 20)": f["fg"] < 20,
        "Funding 7T negativ": f["fund7"] < 0,
        "≥ 30 % unter Jahreshoch": f["dd365"] <= -0.30,
        "Käufer trotz Angst (CVD 14T > 0)": f["cvd14z"] > 0,
        "RSI < 35": f["rsi"] < 35,
        "> 10 % unter MA200": f["ma200"] < -0.10})
    t = pd.DataFrame({
        "Gier (F&G > 75)": f["fg"] > 75,
        "Funding sehr hoch (Top 10 %)": f["fund_pr"] > 0.9,
        "> 40 % über MA200": f["ma200"] > 0.40,
        "RSI > 75": f["rsi"] > 75,
        "Verkäufer trotz Gier (CVD 14T < 0)": f["cvd14z"] < 0,
        "> 150 % über Jahrestief": f["up365"] > 1.5})
    return b, t


def add_scores(d: pd.DataFrame) -> pd.DataFrame:
    f = features(d)
    b, t = conditions(f)
    d = d.copy()
    d["boden_score"] = b.sum(axis=1).astype(int)
    d["top_hitze"] = t.sum(axis=1).astype(int)
    d["best_boden"] = d["boden_score"] >= BEST
    return d


def backtest(d: pd.DataFrame) -> list[dict]:
    c = d["close"]
    f30, f90 = c.shift(-30) / c - 1, c.shift(-90) / c - 1
    dd30 = c[::-1].rolling(30, min_periods=1).min()[::-1].shift(-1) / c - 1
    ok = d["fg"].notna() & d["funding"].notna() & f30.notna()
    rows = []
    for name, col, k in (("Alle Tage", None, 0), ("Boden-Score ≥ 3", "boden_score", 3),
                         ("Boden-Score ≥ 4 (bestes Signal)", "boden_score", BEST),
                         ("Boden-Score ≥ 5 (sehr stark)", "boden_score", STRONG),
                         ("Top-Hitze ≥ 4", "top_hitze", 4), ("Top-Hitze ≥ 5", "top_hitze", 5)):
        m = ok if col is None else ok & (d[col] >= k)
        if not m.any():
            continue
        rows.append({"Zustand": name, "Tage": int(m.sum()), "Ø 30T": float(f30[m].mean()),
                     "30T höher": float((f30[m] > 0).mean()), "Ø 90T": float(f90[m].mean()),
                     "Ø tiefster Punkt 30T": float(dd30[m].mean())})
    return rows


def ml_check(d: pd.DataFrame) -> dict:
    """Walk-Forward-Test eines gelernten Modells (je Jahr nur mit Vergangenheit trainiert) – zur Ehrlichkeit."""
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        return {}
    f = features(d)
    c = d["close"]
    f30 = c.shift(-30) / c - 1
    fmin = c[::-1].rolling(30, min_periods=1).min()[::-1].shift(-1)
    y = ((fmin >= c * 0.92) & (f30 >= 0.10)).astype(float).where(f30.notna())
    ok = f["fg"].notna() & f["fund7"].notna()
    years = [yy for yy in range(2021, d.index.max().year + 1)]
    out = pd.Series(np.nan, index=d.index)
    for yy in years:
        tr = ok & y.notna() & (d.index < pd.Timestamp(f"{yy}-01-01") - pd.Timedelta(days=30))
        te = ok & (d.index.year == yy)
        if tr.sum() < 300 or y[tr].nunique() < 2 or not te.any():
            continue
        med = f[tr].median()
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))
        m.fit(f[tr].fillna(med), y[tr])
        out[te] = m.predict_proba(f[te].fillna(med))[:, 1]
    mm = out.notna() & y.notna()
    if mm.sum() < 100 or y[mm].nunique() < 2:
        return {}
    sc = d["boden_score"] if "boden_score" in d else add_scores(d)["boden_score"]
    return {"ml_auc": float(roc_auc_score(y[mm], out[mm])), "score_auc": float(roc_auc_score(y[mm], sc[mm])),
            "n": int(mm.sum()), "since": int(years[0])}


def status(d: pd.DataFrame) -> dict:
    f = features(d)
    b, t = conditions(f)
    last = d.index[-1]
    bs, th = int(b.loc[last].sum()), int(t.loc[last].sum())
    if bs >= STRONG:
        lvl, txt = "sehr_stark", "Sehr starkes Boden-Signal – historisch 84 % der Fälle 30 Tage später höher."
    elif bs >= BEST:
        lvl, txt = "best", "Bestes Boden-Signal (≥ 4 von 6) – historisch 78 % höher nach 30 Tagen, kleinere Rücksetzer."
    elif th >= 4:
        lvl, txt = "hitze", "Markt überhitzt – nicht neu kaufen, Stops nachziehen. Kein Short-Signal."
    else:
        lvl, txt = "keins", "Kein Top-Signal aktiv – warten."
    return {"date": f"{last:%Y-%m-%d}", "boden_score": bs, "top_hitze": th, "level": lvl, "text": txt,
            "boden_checks": {k: bool(v) for k, v in b.loc[last].items()},
            "top_checks": {k: bool(v) for k, v in t.loc[last].items()}}


def summary(d: pd.DataFrame) -> dict:
    d = add_scores(d)
    return {"status": status(d), "backtest": backtest(d), "ml": ml_check(d)}
