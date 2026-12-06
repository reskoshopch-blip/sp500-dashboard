"""BTC-ML-Modell (Tageswerte): Börsenflüsse (Coin Metrics) + Sentiment/Orderflow (Boden-&-Top-Tabelle) + Kurs.

Streng gegen Selbsttäuschung:
- Walk-Forward: Training nur auf Vergangenheit, alle 90 Tage neu, Test auf die folgenden 90 Tage.
- Purge: die letzten H+1 Tage vor dem Test fliegen aus dem Training (deren Ziel läge im Testfenster).
- Vergleich gegen Basisrate, Trendregel (Kurs > 200-Tage-Schnitt) und Buy & Hold, mit Kosten.
- Ablation: dasselbe Modell OHNE Börsenflüsse → bringen die Flüsse überhaupt etwas?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FLOW = ["netz", "res7", "res30", "res90", "in_pct", "out_z"]
SENT = ["fg", "fg_chg7", "fund7", "cvd_z"]
PRICE = ["ret7", "ret30", "ret90", "vol30", "ma200", "dd365"]
GROUPS = {"Börsenflüsse": FLOW, "Sentiment/Orderflow": SENT, "Kurs": PRICE}
COST = 0.001        # 0,1 % je Positionswechsel (Gebühr + Slippage)


def _z(s: pd.Series, win: int = 365) -> pd.Series:
    r = s.rolling(win, min_periods=180)
    return (s - r.mean()) / r.std()


def features(cm: pd.DataFrame, bt: pd.DataFrame) -> pd.DataFrame:
    """cm: PriceUSD, FlowInExNtv, FlowOutExNtv, SplyExNtv (Tagesindex). bt: close, delta, fg, funding (Index d)."""
    cm = cm.copy()
    cm.index = pd.to_datetime(cm.index).tz_localize(None).normalize()
    bt = bt.copy()
    bt.index = pd.to_datetime(bt.index).tz_localize(None).normalize()
    d = bt[["close"]].join(cm, how="left")
    net = d["FlowInExNtv"] - d["FlowOutExNtv"]
    d["netz"] = _z(net)
    for n in (7, 30, 90):
        d[f"res{n}"] = d["SplyExNtv"].pct_change(n, fill_method=None)
    d["in_pct"] = d["FlowInExNtv"].rolling(730, min_periods=365).rank(pct=True)
    d["out_z"] = _z(d["FlowOutExNtv"])
    d["fg"] = bt["fg"]
    d["fg_chg7"] = bt["fg"].diff(7)
    d["fund7"] = bt["funding"].rolling(7, min_periods=3).mean()
    d["cvd_z"] = _z(bt["delta"].rolling(14, min_periods=10).sum())
    c = d["close"]
    lr = np.log(c).diff()
    for n in (7, 30, 90):
        d[f"ret{n}"] = c.pct_change(n)
    d["vol30"] = lr.rolling(30).std() * np.sqrt(365)
    d["ma200"] = c / c.rolling(200).mean() - 1
    d["dd365"] = c / c.rolling(365, min_periods=200).max() - 1
    d["r1"] = c.shift(-2) / c.shift(-1) - 1          # Tagesrendite, wenn man am Folgetag einsteigt
    return d


def target(d: pd.DataFrame, h: int) -> pd.Series:
    c = d["close"]
    f = c.shift(-1 - h) / c.shift(-1) - 1            # Einstieg am Folgetag
    return (f > 0).astype(float).where(f.notna())


def _model(kind: str):
    if kind == "logit":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=500))
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=40,
                                          l2_regularization=1.0, random_state=0)


def walk_forward(d: pd.DataFrame, h: int = 30, feats: list[str] | None = None, kind: str = "logit",
                 start: str = "2019-10-01", first_test: str = "2021-10-01", step: int = 90) -> pd.DataFrame:
    """Gibt je Testtag: p (Wahrscheinlichkeit «höher in h Tagen»), y, Runde."""
    feats = feats or FLOW + SENT + PRICE
    y = target(d, h)
    X = d[feats]
    data = d.loc[start:]
    t0 = pd.Timestamp(first_test)
    out = []
    k = 1
    while t0 <= data.index[-1]:
        t1 = t0 + pd.Timedelta(days=step)
        tr = data.index[(data.index < t0 - pd.Timedelta(days=h + 1))]
        tr = tr[y.loc[tr].notna().to_numpy()]
        te = data.index[(data.index >= t0) & (data.index < t1)]
        if len(tr) < 365 or len(te) == 0:
            t0 = t1
            continue
        m = _model(kind)
        m.fit(X.loc[tr], y.loc[tr])
        p = m.predict_proba(X.loc[te])[:, 1]
        out.append(pd.DataFrame({"p": p, "y": y.loc[te].to_numpy(), "runde": k}, index=te))
        t0, k = t1, k + 1
    return pd.concat(out) if out else pd.DataFrame(columns=["p", "y", "runde"])


def scores(pr: pd.DataFrame) -> dict:
    s = pr.dropna(subset=["y"])
    if s.empty or s["y"].nunique() < 2:
        return {"Tage": len(s)}
    base = s["y"].mean()
    return {"Tage": len(s), "AUC": roc_auc_score(s["y"], s["p"]),
            "Trefferquote": float(((s["p"] >= 0.5) == (s["y"] == 1)).mean()),
            "Basisrate (immer «höher»)": float(max(base, 1 - base)),
            "Brier": brier_score_loss(s["y"], s["p"]), "Brier Basis": brier_score_loss(s["y"], np.full(len(s), base))}


def strategy(d: pd.DataFrame, pr: pd.DataFrame, long_thr: float = 0.55, short_thr: float | None = None,
             cost: float = COST) -> pd.DataFrame:
    """Tägliche Equity: Long wenn p ≥ long_thr (optional Short wenn p ≤ short_thr), sonst flat. Vergleich B&H, MA200."""
    idx = pr.index
    r = d["r1"].reindex(idx).fillna(0)
    pos = (pr["p"] >= long_thr).astype(float)
    if short_thr is not None:
        pos -= (pr["p"] <= short_thr).astype(float)
    ma = (d["ma200"].reindex(idx) > 0).astype(float)
    out = pd.DataFrame(index=idx)
    for nm, ps in (("ML-Modell", pos), ("Trend (Kurs > 200-T.-Schnitt)", ma), ("Buy & Hold", pd.Series(1.0, index=idx))):
        turn = ps.diff().abs().fillna(ps.abs())
        out[nm] = (1 + ps * r - turn * cost).cumprod()
    out["pos"] = pos
    return out


def perf(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    yrs = max(len(eq) / 365, 1e-9)
    return {"Rendite total": float(eq.iloc[-1] - 1), "Rendite p.a.": float(eq.iloc[-1] ** (1 / yrs) - 1),
            "Sharpe": float(r.mean() / r.std() * np.sqrt(365)) if r.std() > 0 else np.nan,
            "Max. Drawdown": float((eq / eq.cummax() - 1).min())}


def importance(d: pd.DataFrame, pr: pd.DataFrame, h: int, kind: str = "logit") -> pd.DataFrame:
    """Ablation je Gruppe: Walk-Forward ohne diese Gruppe → wie viel AUC geht verloren?"""
    base = scores(pr).get("AUC", np.nan)
    rows = []
    for g, cols in GROUPS.items():
        feats = [c for c in FLOW + SENT + PRICE if c not in cols]
        a = scores(walk_forward(d, h, feats, kind)).get("AUC", np.nan)
        rows.append({"Gruppe weggelassen": g, "AUC ohne": a, "AUC mit allen": base, "Beitrag (AUC)": base - a})
    return pd.DataFrame(rows)


def latest(d: pd.DataFrame, h: int = 30, kind: str = "logit", feats: list[str] | None = None) -> tuple[float, pd.Timestamp]:
    """Heutige Prognose: Training auf allem mit bekanntem Ziel."""
    feats = feats or FLOW + SENT + PRICE
    y = target(d, h)
    data = d.loc["2019-10-01":]
    tr = data.index[y.loc[data.index].notna().to_numpy()]
    m = _model(kind)
    m.fit(data.loc[tr, feats], y.loc[tr])
    t = data[feats].dropna(how="all").index[-1]
    return float(m.predict_proba(data.loc[[t], feats])[:, 1][0]), t
