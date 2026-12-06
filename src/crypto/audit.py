"""Modell-Audit: prüft die BTC-Signale streng statt wohlwollend.

- Einstieg erst zur Eröffnung der NÄCHSTEN Kerze (kein Handel zum Schlusskurs der Signal-Kerze = kein Look-ahead).
- Feste Haltedauer, eine Position pro Strategie (keine überlappenden Trades → unabhängigere Beobachtungen).
- Kosten: Gebühr + Slippage je Seite, Funding konservativ für Long UND Short abgezogen.
- Vergleich gegen Zufall (gleich viele Einstiege an zufälligen Kerzen), immer Long/Short, Buy & Hold.
- Chronologische Abschnitte, Walk-Forward (Konsens-Schwelle nur aus Vergangenheit gewählt), Forward-Test ab Freeze.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.crypto import konsens as ks

FREEZE_UTC = pd.Timestamp("2026-12-06 22:00", tz="UTC")   # ab hier = echter Out-of-Sample-Test (Regeln eingefroren; neu gesetzt 06.12.2026 23:00 nach Entfernen der Heatmap)
FREEZE_HASH = "5fb5b51f0be0"                             # Fingerabdruck von konsens.py beim Einfrieren
FEE = 0.0005        # 0,05 % Taker je Seite (Binance USDT-M)
SLIP = 0.0002       # 0,02 % Slippage je Seite
FUND_8H = 0.0001    # 0,01 % Funding je 8 Std. – konservativ für beide Richtungen abgezogen
MIN_TRADES = 30     # darunter gilt nichts als Beweis


def rules_hash() -> str:
    """Fingerabdruck der Signal-Regeln (ganze konsens.py). Ändert er sich, ist der Forward-Test nicht mehr sauber."""
    return hashlib.sha256(Path(ks.__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]   # Windows = Linux


def bar_hours(idx: pd.DatetimeIndex) -> float:
    if len(idx) < 2:
        return 1.0
    return float(pd.Series(idx).diff().median() / pd.Timedelta(hours=1))


def cost(hold: int, bh: float, fee: float = FEE, slip: float = SLIP, fund8h: float = FUND_8H) -> float:
    return 2 * (fee + slip) + fund8h * hold * bh / 8


def trades(sig: pd.Series, px: pd.DataFrame, side: str, hold: int, gap: int | None = None,
           fee: float = FEE, slip: float = SLIP, fund8h: float = FUND_8H) -> pd.DataFrame:
    """Signal → Trades. Einstieg Eröffnung Kerze i+1, Ausstieg Schluss Kerze i+hold. Neue Episode erst nach `gap`
    Kerzen ohne Signal und nur wenn keine Position offen ist."""
    cols = ["Signal", "Einstieg", "Ausstieg", "Richtung", "brutto", "netto"]
    if px is None or px.empty or sig is None:
        return pd.DataFrame(columns=cols)
    s = sig.reindex(px.index).fillna(False).astype(bool)
    st_ = ks._starts(s, gap or hold).astype(bool).to_numpy()
    c = px["close"].to_numpy(float)
    o = px["open"].to_numpy(float) if "open" in px else np.r_[c[:1], c[:-1]]
    o = np.where(np.isfinite(o), o, np.r_[c[:1], c[:-1]])
    sign = 1 if side == "Long" else -1
    k = cost(hold, bar_hours(px.index), fee, slip, fund8h)
    rows, busy = [], -1
    for i in np.flatnonzero(st_):
        j = i + hold
        if i <= busy or j >= len(c):
            continue
        g = sign * (c[j] / o[i + 1] - 1)
        rows.append((px.index[i], px.index[i + 1], px.index[j], side, g, g - k))
        busy = j
    return pd.DataFrame(rows, columns=cols)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (m - h, m + h)


def metrics(tr: pd.DataFrame, days: float) -> dict:
    r = tr["netto"].to_numpy(float) if len(tr) else np.array([])
    n = len(r)
    out = {"Trades": n}
    if n == 0:
        return out | {k: np.nan for k in ("Trefferquote", "KI 95 % von", "KI 95 % bis", "Ø netto", "Median",
                                          "Profit Factor", "Sharpe", "Sortino", "Max. Drawdown", "Summe netto",
                                          "Verlustserie", "p (t-Test)")}
    wins = int((r > 0).sum())
    lo, hi = wilson(wins, n)
    sd = r.std(ddof=1) if n > 1 else np.nan
    neg = r[r < 0]
    dsd = math.sqrt((neg ** 2).mean()) if len(neg) else np.nan
    per_year = n / max(days / 365, 1e-9)
    eq = np.cumprod(1 + r)
    dd = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min())
    streak = best = 0
    for x in r:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    p = float(stats.ttest_1samp(r, 0).pvalue) if n > 2 and sd > 0 else np.nan
    return out | {"Trefferquote": wins / n, "KI 95 % von": lo, "KI 95 % bis": hi, "Ø netto": float(r.mean()),
                  "Median": float(np.median(r)),
                  "Profit Factor": float(r[r > 0].sum() / -neg.sum()) if len(neg) and neg.sum() < 0 else np.inf,
                  "Sharpe": float(r.mean() / sd * math.sqrt(per_year)) if sd and sd > 0 else np.nan,
                  "Sortino": float(r.mean() / dsd * math.sqrt(per_year)) if dsd and dsd > 0 else np.nan,
                  "Max. Drawdown": dd, "Summe netto": float(eq[-1] - 1), "Verlustserie": best, "p (t-Test)": p}


def fwd_returns(px: pd.DataFrame, side: str, hold: int, **kw) -> np.ndarray:
    """Netto-Rendite, wenn man an JEDER Kerze einsteigt (Basis «immer Long/Short»)."""
    c = px["close"].to_numpy(float)
    o = px["open"].to_numpy(float) if "open" in px else np.r_[c[:1], c[:-1]]
    sign = 1 if side == "Long" else -1
    n = len(c) - hold - 1
    if n <= 0:
        return np.array([])
    g = sign * (c[hold + 1:hold + 1 + n] / o[1:1 + n] - 1)
    return g - cost(hold, bar_hours(px.index), **kw)


def random_p(px: pd.DataFrame, side: str, hold: int, n: int, actual: float, sims: int = 2000, seed: int = 7,
             **kw) -> tuple[float, float]:
    """Zufalls-Baseline: n Einstiege an zufälligen Kerzen. p = Anteil Zufalls-Ø ≥ echter Ø. Gibt (p, Ø Zufall)."""
    r = fwd_returns(px, side, hold, **kw)
    r = r[np.isfinite(r)]
    if n == 0 or len(r) < n or not np.isfinite(actual):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = r[rng.integers(0, len(r), size=(sims, n))].mean(axis=1)
    return float((np.sum(means >= actual) + 1) / (sims + 1)), float(means.mean())


def benchmarks(px: pd.DataFrame, hold: int, **kw) -> pd.DataFrame:
    rows = []
    for side in ("Long", "Short"):
        r = fwd_returns(px, side, hold, **kw)
        r = r[np.isfinite(r)]
        rows.append({"Basis": f"Immer {side} (jede Kerze, gleiche Haltedauer)", "Trefferquote":
                     float((r > 0).mean()) if len(r) else np.nan, "Ø netto": float(r.mean()) if len(r) else np.nan})
    c = px["close"]
    rows.append({"Basis": "Buy & Hold über den ganzen Zeitraum", "Trefferquote": np.nan,
                 "Ø netto": float(c.iloc[-1] / c.iloc[0] - 1) if len(c) > 1 else np.nan})
    return pd.DataFrame(rows)


def evaluate(name: str, sig: pd.Series, px: pd.DataFrame, side: str, hold: int, **kw) -> tuple[dict, pd.DataFrame]:
    tr = trades(sig, px, side, hold, **kw)
    days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1) if len(px) > 1 else 0
    m = metrics(tr, days)
    p, rnd = random_p(px, side, hold, m["Trades"], m.get("Ø netto", np.nan), **kw)
    return {"Strategie": name, "Richtung": side, **m, "Ø Zufall": rnd, "p vs. Zufall": p}, tr


def segments(tr: pd.DataFrame, idx: pd.DatetimeIndex, days: float, parts=(0.6, 0.2, 0.2)) -> pd.DataFrame:
    """Chronologische Abschnitte: alt (60 %) · mittel (20 %) · neu (20 %)."""
    t0, t1 = idx[0], idx[-1]
    span = t1 - t0
    edges = [t0]
    for p in np.cumsum(parts):
        edges.append(t0 + span * p)
    names = ("Abschnitt 1 · alt (60 %)", "Abschnitt 2 · mittel (20 %)", "Abschnitt 3 · neu (20 %)")
    rows = []
    for nm, a, b, f in zip(names, edges[:-1], edges[1:], parts):
        sub = tr[(tr["Signal"] >= a) & (tr["Signal"] < b if b < t1 else tr["Signal"] <= b)] if len(tr) else tr
        rows.append({"Abschnitt": nm, "von": a, "bis": b, **metrics(sub, days * f)})
    return pd.DataFrame(rows)


def forward(tr: pd.DataFrame, days_after: float) -> dict:
    sub = tr[tr["Signal"] >= FREEZE_UTC] if len(tr) else tr
    return metrics(sub, max(days_after, 1e-9))


def konsens_signal(kd: pd.DataFrame, side: str, thr: float, confirm: bool = False) -> pd.Series:
    if side == "Long":
        s = (kd["score"] >= thr) & (kd["n_long"] >= ks.MIN_MODELS)
        if confirm:
            s &= ks.long_confirm(kd)
        return s
    return (kd["score"] <= -thr) & (kd["n_short"] >= ks.MIN_MODELS)


def walk_forward(kd: pd.DataFrame, side: str, grid: tuple, default: float, hold: int, train_days: float,
                 test_days: float, confirm: bool = False, **kw) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Schwelle in jedem Trainingsfenster neu wählen (beste Summe netto, mind. 2 Trades, sonst Standard) und NUR
    auf dem folgenden Testfenster handeln. Fenster rollt weiter. Ergebnis: Runden + alle Test-Trades."""
    lists = {t: trades(konsens_signal(kd, side, t, confirm), kd, side, hold, **kw) for t in grid}
    t0, t1 = kd.index[0], kd.index[-1]
    tr_d, te_d = pd.Timedelta(days=train_days), pd.Timedelta(days=test_days)
    rows, oos = [], []
    start, k = t0, 1
    while start + tr_d + te_d <= t1 + pd.Timedelta(hours=1):
        a, b, c = start, start + tr_d, start + tr_d + te_d
        best, best_sum, best_n = default, -np.inf, 0
        for t, tr in lists.items():
            sub = tr[(tr["Signal"] >= a) & (tr["Ausstieg"] < b)]      # Trade muss im Training abgeschlossen sein
            if len(sub) >= 2 and sub["netto"].sum() > best_sum:
                best, best_sum, best_n = t, sub["netto"].sum(), len(sub)
        test = lists[best]
        test = test[(test["Signal"] >= b) & (test["Signal"] < c)]
        oos.append(test)
        rows.append({"Runde": k, "Training": f"{a:%d.%m.%y}–{b:%d.%m.%y}", "Test": f"{b:%d.%m.%y}–{c:%d.%m.%y}",
                     "Schwelle gewählt": best, "Train-Trades": best_n,
                     "Train Summe": best_sum if np.isfinite(best_sum) else np.nan, "Test-Trades": len(test),
                     "Test Trefferquote": float((test["netto"] > 0).mean()) if len(test) else np.nan,
                     "Test Ø netto": float(test["netto"].mean()) if len(test) else np.nan})
        start += te_d
        k += 1
    allo = pd.concat(oos) if oos else pd.DataFrame(columns=["Signal", "netto"])
    return pd.DataFrame(rows), allo


def regimes(tr: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    """Trades nach Marktphase beim Signal: Trend (30-Tage-Rendite) und Volatilität (24 Std. vs. 30-Tage-Median)."""
    if tr.empty:
        return pd.DataFrame()
    bh = bar_hours(px.index)
    n30, n24 = max(int(round(720 / bh)), 2), max(int(round(24 / bh)), 2)
    c = px["close"]
    r30 = c / c.shift(n30) - 1
    vol = np.log(c).diff().rolling(n24).std()
    vmed = vol.rolling(n30, min_periods=n24).median()
    t = tr.copy()
    t["Trend"] = pd.cut(r30.reindex(t["Signal"]).to_numpy(), [-np.inf, -0.10, 0.10, np.inf],
                        labels=["Bärisch (30 T. < −10 %)", "Seitwärts", "Bullisch (30 T. > +10 %)"])
    hv = (vol.reindex(t["Signal"]) > vmed.reindex(t["Signal"])).to_numpy()
    t["Volatilität"] = np.where(pd.isna(vmed.reindex(t["Signal"]).to_numpy()), "unbekannt",
                                np.where(hv, "hoch", "tief"))
    rows = []
    for col in ("Richtung", "Trend", "Volatilität"):
        for k, g in t.groupby(col, observed=True):
            rows.append({"Gruppe": col, "Phase": str(k), "Trades": len(g),
                         "Trefferquote": float((g["netto"] > 0).mean()), "Ø netto": float(g["netto"].mean())})
    return pd.DataFrame(rows)


def ablation(series: dict, liq_green: bool, side: str, thr: float, hold: int, lt: float | None = None,
             confirm: bool = False, **kw) -> pd.DataFrame:
    """Konsens ohne je ein Modell: verbessert oder verschlechtert das Weglassen das Ergebnis?"""
    def run(ser):
        kd = ks.konsens_score(ser, liq_green, threshold=thr, long_threshold=lt, confirm_long=confirm)
        if kd.empty or "close" not in kd:
            return None
        col = "kons_long" if side == "Long" else "kons_short"
        tr = trades(kd[col], kd, side, hold, **kw)
        days = (kd.index[-1] - kd.index[0]) / pd.Timedelta(days=1)
        return metrics(tr, days)
    base = run(series)
    if base is None:
        return pd.DataFrame()
    rows = [{"Variante": "Alle Modelle", "Trades": base["Trades"], "Trefferquote": base["Trefferquote"],
             "Ø netto": base["Ø netto"], "Δ Ø netto": 0.0}]
    for k in series:
        if k not in ks.WEIGHTS:
            continue
        m = run({kk: v for kk, v in series.items() if kk != k})
        if m is None:
            continue
        d = (m["Ø netto"] - base["Ø netto"]) if np.isfinite(m.get("Ø netto", np.nan)) and \
            np.isfinite(base.get("Ø netto", np.nan)) else np.nan
        rows.append({"Variante": f"ohne {k}", "Trades": m["Trades"], "Trefferquote": m["Trefferquote"],
                     "Ø netto": m["Ø netto"], "Δ Ø netto": d})
    return pd.DataFrame(rows)


def recommend(row: dict, last_seg: float) -> str:
    n, mean, p = row.get("Trades", 0), row.get("Ø netto", np.nan), row.get("p vs. Zufall", np.nan)
    if n < 10:
        return "Zu wenig Daten"
    if not np.isfinite(mean) or mean <= 0:
        return "Kein Mehrwert nach Kosten"
    if n >= MIN_TRADES and p < 0.05 and np.isfinite(last_seg) and last_seg > 0:
        return "Behalten (weiter prüfen)"
    return "Beobachten"


def verdict(insample: dict, wf: dict | None, fwd: dict, p_rand: float) -> tuple[int, str, list[str]]:
    """Einordnung nach der Audit-Skala 1–5 – streng, mit Begründung aus Messwerten."""
    labels = {1: "NICHT VALIDIERT", 2: "OVERFITTED", 3: "KEINE NACHGEWIESENE EDGE", 4: "INTERESSANTE EDGE",
              5: "ROBUST VALIDATED"}
    why = []
    n_is, m_is = insample.get("Trades", 0), insample.get("Ø netto", np.nan)
    n_wf, m_wf = (wf or {}).get("Trades", 0), (wf or {}).get("Ø netto", np.nan)
    n_fw, m_fw = fwd.get("Trades", 0), fwd.get("Ø netto", np.nan)
    why.append(f"In-Sample: {n_is} Trades, Ø netto {m_is:+.2%}" if np.isfinite(m_is) else f"In-Sample: {n_is} Trades")
    if wf is not None:
        why.append(f"Walk-Forward (Out-of-Sample): {n_wf} Trades, Ø netto {m_wf:+.2%}" if np.isfinite(m_wf)
                   else f"Walk-Forward: {n_wf} Trades")
    why.append(f"Forward-Test seit Freeze: {n_fw} Trades" + (f", Ø netto {m_fw:+.2%}" if np.isfinite(m_fw) else ""))
    if np.isfinite(p_rand):
        why.append(f"p vs. Zufall (In-Sample): {p_rand:.3f}")
    oos_n = max(n_wf, n_fw)
    if n_is < MIN_TRADES and oos_n < MIN_TRADES:
        why.append(f"Unter {MIN_TRADES} unabhängigen Trades → keine belastbare Aussage möglich.")
        return 1, labels[1], why
    if np.isfinite(m_is) and m_is > 0 and wf is not None and n_wf >= 10 and np.isfinite(m_wf) and m_wf <= 0:
        why.append("Positiv In-Sample, aber negativ Out-of-Sample → typisches Overfitting.")
        return 2, labels[2], why
    if not np.isfinite(p_rand) or p_rand >= 0.05 or not np.isfinite(m_is) or m_is <= 0:
        why.append("Nicht signifikant besser als zufällige Einstiege nach Kosten.")
        return 3, labels[3], why
    if n_fw < MIN_TRADES:
        why.append(f"Positiv, aber der echte Forward-Test hat erst {n_fw} von {MIN_TRADES} Trades.")
        return 4, labels[4], why
    if np.isfinite(m_fw) and m_fw > 0:
        return 5, labels[5], why
    why.append("Forward-Test nicht positiv.")
    return 3, labels[3], why
