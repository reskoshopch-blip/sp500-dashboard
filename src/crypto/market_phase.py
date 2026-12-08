"""Marktphasen: Kapitulation · Bullische Akkumulation · Verteilung an Retail · Trend (nicht dagegen handeln).

Tagesdaten über ~3 Jahre (Hyblock-Limit). Alle Regeln sind VOR dem Test festgelegt und werden nicht optimiert.
Jedes Merkmal nutzt nur Daten bis zum Tagesschluss t; gemessen wird ab dem Schluss von t+1 (Einstieg am Folgetag).

Prüfung je Phase (wie im Merkmal-Labor):
- Rendite danach (7/14/30/60 T.) gegen alle Tage
- beide Hälften müssen in die erwartete Richtung zeigen
- Placebo: Phasen-Maske 1000× kreisförmig verschoben (erhält Trends) → p; ✅ nur bei p < P_MAX
ML: logistische Regression, Walk-Forward (nur Vergangenheit), sagt «BTC in 30 T. höher?». Zählt nur, wenn
sie aus der Stichprobe besser ist als die einfache 200-Tage-Regel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ZWIN, ZMIN = 365, 120
H = (7, 14, 30, 60)
MAIN_H = 30
N_SHIFT = 1000
P_MAX = 0.01            # 5 Phasen getestet → 0,05 / 5
GAP = 5                 # Tage Pause, ab der eine neue Episode zählt

# key: (Name, erwartete Richtung, Handlungsregel, Farbe, Regel-Text)
PHASES = {
    "kapitulation": ("🩸 Kapitulation", +1, "Ausverkauf läuft – nicht short nachlaufen, auf Boden-Bestätigung warten",
                     "#8e44ad", "Kurs ≥ 20 % unter 90-T.-Hoch UND 7 T. ≤ −10 % UND (Long-Liquidationen 3 T. z ≥ 2 "
                                "ODER Open Interest 3 T. z ≤ −2 ODER Retail-CVD 14 T. z ≤ −1,5)"),
    "akkumulation": ("🟢 Bullische Akkumulation", +1, "Wale sammeln unten ein – Long-Setups bevorzugen",
                     "#1baf7a", "Kurs ≥ 15 % unter 90-T.-Hoch, Fall gestoppt (30 T. > −5 %) UND (Wal-CVD 14 T. z ≥ 0,5 "
                                "und Retail-CVD z ≤ 0 ODER Margin-Lending-Perzentil ≤ 10 und Wale > Retail positioniert)"),
    "verteilung": ("🔴 Verteilung an Retail", -1, "Wale verkaufen an Retail – keine neuen Longs, Gewinne sichern",
                   "#e34948", "Kurs ≤ 7 % unter 90-T.-Hoch UND (Wal-CVD 14 T. z ≤ −0,5 und Retail-CVD z ≥ 0 ODER "
                              "Margin-Lending-Perzentil ≥ 90 und Retail > Wale positioniert)"),
    "trend_auf": ("📈 Aufwärtstrend", +1, "Nicht gegen den Markt: keine Shorts",
                  "#5b8def", "Kurs über 200-T.-Schnitt UND 50-T.-Schnitt steigt (20 T.)"),
    "trend_ab": ("📉 Abwärtstrend", -1, "Nicht gegen den Markt: keine Longs (ausser Kapitulation/Akkumulation)",
                 "#f39c12", "Kurs unter 200-T.-Schnitt UND 50-T.-Schnitt fällt (20 T.)"),
    "neutral": ("⚪ Neutral / Übergang", 0, "Kein klares Bild – kleine Positionen oder abwarten", "#7f8c8d",
                "keine der Regeln oben"),
}
ORDER = ["kapitulation", "akkumulation", "verteilung", "trend_auf", "trend_ab"]
FEATS = ["dd90", "ret7", "ret30", "ma200_dist", "slope50", "wz", "rz", "liqz", "oiz", "mlr_pct", "wvr_s"]
FEAT_NAMES = {"dd90": "Abstand 90-T.-Hoch", "ret7": "Rendite 7 T.", "ret30": "Rendite 30 T.",
              "ma200_dist": "Abstand 200-T.-Schnitt", "slope50": "Steigung 50-T.-Schnitt", "wz": "Wal-CVD 14 T. (z)",
              "rz": "Retail-CVD 14 T. (z)", "liqz": "Long-Liquidationen 3 T. (z)", "oiz": "Open Interest 3 T. (z)",
              "mlr_pct": "Margin Lending Perzentil", "wvr_s": "Whale vs Retail Delta (3 T.)"}


def _day(s: pd.Series | pd.DataFrame):
    from src.crypto.margin_lending import _days
    s = s.copy()
    s.index = _days(s.index)
    return s.groupby(level=0).last().sort_index()


def fetch(days: int = 1090, key: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Tageskurse + Hyblock (CVD Wale/Retail, OI, Liquidationen, Margin Lending, Whale vs Retail). Nur in der App."""
    import time

    from src.crypto import hyblock_api as hb
    from src.crypto import konsens as ks
    from src.crypto import margin_lending as ml
    from src.crypto import whale_regime as wr
    from src.crypto.btc_signal import fetch_klines
    err: dict = {}
    kl = fetch_klines("BTCUSDT", days, None, None, "1d")
    px = pd.DataFrame({c: kl[c].to_numpy(float) for c in ("open", "high", "low", "close")},
                      index=pd.to_datetime(kl["ts"], utc=True))
    parts = [_day(px)]
    for nm, fn, cols in (("CVD", lambda: ks.cvd_inputs("1d", days, key), ("vd_whale", "vd_retail")),
                         ("OI/Liquidationen", lambda: ks.hyblock_inputs("1d", days, key), ("oi_delta", "liq_long"))):
        try:
            d = fn()
            parts.append(_day(d[[c for c in cols if c in d]]))
        except Exception as exc:  # noqa: BLE001
            err[nm] = str(exc)[:200]
    try:
        mlr, _close, info = ml.fetch(days, key)
        parts.append(mlr.rename("mlr"))
        err["_mlr_quelle"] = info.get("path")
    except Exception as exc:  # noqa: BLE001
        err["Margin Lending"] = str(exc)[:200]
    h = hb.Hyblock(key)
    try:
        end = int(time.time())
        for path in list(dict.fromkeys(list(wr.PATHS["wvr"]) + ks._catalog_find(h, wr.PATTERNS["wvr"]))):
            try:
                d = ks._paged(h, path, "1d", end - days * 86400, end, exchange=hb.PERP_EX)
            except Exception:  # noqa: BLE001
                continue
            s = ks._first_num(d, wr.PREFER["wvr"])
            if s is not None and s.notna().sum() > 100:
                parts.append(_day(s.rename("wvr")))
                break
        else:
            err["Whale vs Retail"] = "nicht gefunden"
    finally:
        h.close()
    df = pd.concat(parts, axis=1)
    return df.loc[df["close"].notna()], err


def _z(s: pd.Series) -> pd.Series:
    r = s.rolling(ZWIN, min_periods=ZMIN)
    return (s - r.mean()) / r.std()


def features(df: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=df.index)
    c = df["close"]
    d["close"] = c
    ma200, ma50 = c.rolling(200, min_periods=150).mean(), c.rolling(50).mean()
    d["dd90"] = c / c.rolling(90, min_periods=30).max() - 1
    d["ret7"] = c / c.shift(7) - 1
    d["ret30"] = c / c.shift(30) - 1
    d["ma200_dist"] = c / ma200 - 1
    d["slope50"] = ma50 / ma50.shift(20) - 1
    nan = pd.Series(np.nan, index=df.index)
    g = lambda k: df[k] if k in df and df[k].notna().sum() > 50 else nan  # noqa: E731
    d["wz"] = _z(g("vd_whale").rolling(14, min_periods=10).sum())
    d["rz"] = _z(g("vd_retail").rolling(14, min_periods=10).sum())
    d["liqz"] = _z(g("liq_long").rolling(3).sum())
    d["oiz"] = _z(g("oi_delta").rolling(3).sum())
    m = g("mlr").ffill(limit=3)
    d["mlr_pct"] = m.rolling(365, min_periods=180).rank(pct=True) * 100
    d["wvr_s"] = g("wvr").rolling(3, min_periods=2).mean()
    for n in H:                                           # Einstieg am Schluss des Folgetags
        d[f"f{n}"] = c.shift(-1 - n) / c.shift(-1) - 1
    return d


def phases(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    ge = lambda k, v: d[k].ge(v).fillna(False)   # noqa: E731  (fehlende Daten = Bedingung nicht erfüllt)
    le = lambda k, v: d[k].le(v).fillna(False)   # noqa: E731
    gt = lambda k, v: d[k].gt(v).fillna(False)   # noqa: E731
    lt = lambda k, v: d[k].lt(v).fillna(False)   # noqa: E731
    r = {
        "kapitulation": le("dd90", -0.20) & le("ret7", -0.10) & (ge("liqz", 2) | le("oiz", -2) | le("rz", -1.5)),
        "akkumulation": le("dd90", -0.15) & gt("ret30", -0.05) &
                        ((ge("wz", 0.5) & le("rz", 0)) | (le("mlr_pct", 10) & gt("wvr_s", 0))),
        "verteilung": ge("dd90", -0.07) & ((le("wz", -0.5) & ge("rz", 0)) | (ge("mlr_pct", 90) & lt("wvr_s", 0))),
        "trend_auf": gt("ma200_dist", 0) & gt("slope50", 0),
        "trend_ab": lt("ma200_dist", 0) & lt("slope50", 0),
    }
    ph = pd.Series("neutral", index=d.index, dtype=object)
    for k in reversed(ORDER):                              # erste Regel in ORDER hat Vorrang
        ph[r[k]] = k
    ph[d["ma200_dist"].isna()] = None
    d["phase"] = ph
    for k, v in r.items():
        d[f"is_{k}"] = v
    return d


def _episodes(m: pd.Series) -> int:
    m = m.fillna(False).astype(bool)
    start = m & ~m.shift(1, fill_value=False).rolling(GAP, min_periods=1).max().astype(bool)
    return int(start.sum())


def placebo_p(mask: pd.Series, f: pd.Series, sign: int, n: int = N_SHIFT, seed: int = 0) -> float:
    """Einseitig in erwarteter Richtung: Anteil kreisförmig verschobener Masken mit mind. so grossem Vorsprung."""
    s = pd.concat([mask.astype(float), f], axis=1).dropna()
    if len(s) < 300 or s.iloc[:, 0].sum() < 10:
        return np.nan
    m, y = s.iloc[:, 0].to_numpy().astype(bool), s.iloc[:, 1].to_numpy()
    real = sign * (y[m].mean() - y.mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for k in rng.integers(60, len(m) - 60, size=n):
        mk = np.roll(m, k)
        cnt += sign * (y[mk].mean() - y.mean()) >= real
    return float((cnt + 1) / (n + 1))


def evaluate(d: pd.DataFrame, n_shift: int = N_SHIFT) -> pd.DataFrame:
    """Pro Phase: Tage, Episoden, «höher»-Quote und Ø je Horizont, Vorsprung vs. alle Tage, Hälften, Placebo, Urteil.
    Phase = zugeteilte Phase (mit Vorrang). Für Trend-Phasen ist die Frage: verliert man, wenn man dagegen handelt?"""
    v = d.dropna(subset=["phase", f"f{MAIN_H}"])
    if v.empty:
        return pd.DataFrame()
    mid = v.index[0] + (v.index[-1] - v.index[0]) / 2
    base = v[f"f{MAIN_H}"]
    rows = []
    for k in ORDER + ["neutral"]:
        name, sign, rule, _c, _t = PHASES[k]
        m = v["phase"].eq(k)
        row = {"Phase": name, "Tage": int(m.sum()), "Episoden": _episodes(m)}
        for n in H:
            x = v.loc[m, f"f{n}"].dropna()
            row[f"{n} T. höher"] = float((x > 0).mean()) if len(x) else np.nan
            row[f"Ø {n} T."] = float(x.mean()) if len(x) else np.nan
        x = v.loc[m, f"f{MAIN_H}"]
        row["Vorsprung 30 T."] = float(x.mean() - base.mean()) if len(x) else np.nan
        h1 = v.loc[m & (v.index < mid), f"f{MAIN_H}"].mean() - v.loc[v.index < mid, f"f{MAIN_H}"].mean()
        h2 = v.loc[m & (v.index >= mid), f"f{MAIN_H}"].mean() - v.loc[v.index >= mid, f"f{MAIN_H}"].mean()
        row["1. Hälfte"], row["2. Hälfte"] = h1, h2
        p = placebo_p(m, v[f"f{MAIN_H}"], sign, n_shift) if sign else np.nan
        row["p (Placebo)"] = p
        if not sign:
            verdict = "– Referenz"
        elif row["Tage"] < 30 or row["Episoden"] < 3:
            verdict = "– zu wenig Fälle"
        elif sign * h1 > 0 and sign * h2 > 0 and np.isfinite(p) and p < P_MAX:
            verdict = "✅ funktioniert"
        elif sign * h1 > 0 and sign * h2 > 0:
            verdict = "🟡 richtige Richtung, nicht signifikant"
        else:
            verdict = "❌ kein Vorteil"
        row["Urteil"], row["Handlung"], row["key"] = verdict, rule, k
        rows.append(row)
    rows.append({"Phase": "Alle Tage (Basis)", "Tage": len(v), "Episoden": None,
                 **{f"{n} T. höher": float((v[f'f{n}'].dropna() > 0).mean()) for n in H},
                 **{f"Ø {n} T.": float(v[f"f{n}"].mean()) for n in H}, "key": "base"})
    return pd.DataFrame(rows)


def episodes_table(d: pd.DataFrame) -> pd.DataFrame:
    """Alle Phasen-Abschnitte (zugeteilte Phase), mit Kurs am Anfang/Ende und was in 30 T. danach passierte."""
    v = d.dropna(subset=["phase"])
    if v.empty:
        return pd.DataFrame()
    grp = (v["phase"] != v["phase"].shift()).cumsum()
    rows = []
    for _, g in v.groupby(grp):
        k = g["phase"].iloc[0]
        rows.append({"Phase": PHASES[k][0], "von": g.index[0], "bis": g.index[-1], "Tage": len(g),
                     "BTC Start": g["close"].iloc[0], "BTC Ende": g["close"].iloc[-1],
                     "In der Phase": g["close"].iloc[-1] / g["close"].iloc[0] - 1,
                     "30 T. nach Start": g[f"f{MAIN_H}"].iloc[0], "key": k})
    return pd.DataFrame(rows)


def current(d: pd.DataFrame) -> dict:
    v = d.dropna(subset=["phase"])
    if v.empty:
        return {}
    k = v["phase"].iloc[-1]
    ch = v["phase"].ne(v["phase"].shift())
    since = v.index[ch.to_numpy().nonzero()[0][-1]]
    also = [PHASES[x][0] for x in ORDER if x != k and bool(v[f"is_{x}"].iloc[-1])]
    return {"key": k, "since": since, "t": v.index[-1], "row": v.iloc[-1], "also": also}


# ---------------------------------------------------------------- ML (Walk-Forward)
def walk_forward(d: pd.DataFrame, h: int = MAIN_H, step: int = 30, min_train: int = 365) -> pd.DataFrame:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    feats = [f for f in FEATS if f in d and d[f].notna().sum() > 200]
    y = (d[f"f{h}"] > 0).astype(float).where(d[f"f{h}"].notna())
    data = d.dropna(subset=["ma200_dist"])
    if len(data) < min_train + step:
        return pd.DataFrame(columns=["p", "y"])
    out = []
    t0 = data.index[0] + pd.Timedelta(days=min_train)
    while t0 <= data.index[-1]:
        t1 = t0 + pd.Timedelta(days=step)
        tr = data.index[data.index < t0 - pd.Timedelta(days=h + 1)]
        tr = tr[y.loc[tr].notna().to_numpy()]
        te = data.index[(data.index >= t0) & (data.index < t1)]
        if len(tr) >= 200 and len(te) and y.loc[tr].nunique() == 2:
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=0.3, max_iter=500))
            fs = [f for f in feats if data.loc[tr, f].notna().sum() >= 100]     # nur Merkmale mit Trainingsdaten
            m.fit(data.loc[tr, fs], y.loc[tr])
            out.append(pd.DataFrame({"p": m.predict_proba(data.loc[te, fs])[:, 1], "y": y.loc[te].to_numpy()},
                                    index=te))
        t0 = t1
    pr = pd.concat(out) if out else pd.DataFrame(columns=["p", "y"])
    pr.attrs["feats"] = feats
    return pr


def ml_scores(d: pd.DataFrame, pr: pd.DataFrame) -> dict:
    from sklearn.metrics import roc_auc_score
    s = pr.dropna(subset=["y"])
    if len(s) < 60 or s["y"].nunique() < 2:
        return {"Tage": len(s)}
    trend = (d.loc[s.index, "ma200_dist"] > 0).astype(float)
    auc = float(roc_auc_score(s["y"], s["p"]))
    auc_t = float(roc_auc_score(s["y"], d.loc[s.index, "ma200_dist"]))
    mid = s.index[0] + (s.index[-1] - s.index[0]) / 2
    halves = [float(roc_auc_score(x["y"], x["p"])) if x["y"].nunique() == 2 else np.nan
              for x in (s[s.index < mid], s[s.index >= mid])]
    hit = float(((s["p"] >= 0.5) == (s["y"] == 1)).mean())
    hit_t = float((trend == s["y"]).mean())
    ok = auc >= 0.55 and auc > auc_t and all(np.isfinite(h) and h > 0.5 for h in halves)
    return {"Tage": len(s), "AUC ML": auc, "AUC 200-T.-Abstand": auc_t, "AUC 1. Hälfte": halves[0],
            "AUC 2. Hälfte": halves[1], "Treffer ML": hit, "Treffer 200-T.-Regel": hit_t,
            "Urteil": "✅ ML schlägt die 200-T.-Regel" if ok else "❌ ML bringt nichts über die 200-T.-Regel hinaus"}


def ml_placebo(pr: pd.DataFrame, n: int = N_SHIFT, seed: int = 0) -> dict:
    """Nur zur Prüfung: Vorhersagen kreisförmig gegen die Ergebnisse verschoben (erhält Trends und Überlappung).
    p = Anteil Verschiebungen mit AUC ≥ echter AUC. Ändert das Urteil nicht."""
    from sklearn.metrics import roc_auc_score
    s = pr.dropna(subset=["y"])
    if len(s) < 200 or s["y"].nunique() < 2:
        return {}
    p, y = s["p"].to_numpy(), s["y"].to_numpy()
    real = roc_auc_score(y, p)
    rng = np.random.default_rng(seed)
    sims = np.array([roc_auc_score(y, np.roll(p, k)) for k in rng.integers(60, len(p) - 60, size=n)])
    return {"AUC": float(real), "p": float(((sims >= real).sum() + 1) / (n + 1)),
            "Zufall 95 %": float(np.quantile(sims, 0.95)), "Zufall Ø": float(sims.mean())}


def ml_latest(d: pd.DataFrame, h: int = MAIN_H) -> float | None:
    """Heutige Wahrscheinlichkeit: Modell auf allen abgeschlossenen Tagen trainiert (Ziel bekannt)."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    feats = [f for f in FEATS if f in d and d[f].notna().sum() > 200]
    y = (d[f"f{h}"] > 0).astype(float).where(d[f"f{h}"].notna())
    tr = d.index[y.notna().to_numpy() & d["ma200_dist"].notna().to_numpy()]
    if len(tr) < 200 or y.loc[tr].nunique() < 2:
        return None
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=500))
    m.fit(d.loc[tr, feats], y.loc[tr])
    return float(m.predict_proba(d[feats].iloc[[-1]])[:, 1][0])


def ml_weights(d: pd.DataFrame, h: int = MAIN_H) -> pd.DataFrame:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    feats = [f for f in FEATS if f in d and d[f].notna().sum() > 200]
    y = (d[f"f{h}"] > 0).astype(float).where(d[f"f{h}"].notna())
    tr = d.index[y.notna().to_numpy() & d["ma200_dist"].notna().to_numpy()]
    if len(tr) < 200 or y.loc[tr].nunique() < 2:
        return pd.DataFrame()
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=500))
    m.fit(d.loc[tr, feats], y.loc[tr])
    w = m[-1].coef_[0]
    return pd.DataFrame({"Merkmal": [FEAT_NAMES.get(f, f) for f in feats], "Gewicht": w}) \
        .sort_values("Gewicht", key=np.abs, ascending=False)
