"""Regime-Lab: Welches Tool funktioniert in welchem Marktregime?

Regime (Tageswerte, nur Vergangenheit, Regeln vorher festgelegt):
- Akkumulation  = Seitwärts (45-Tage-Spanne < 25 %) UNTER dem 200-Tage-Schnitt
- Verteilung    = Seitwärts ÜBER dem 200-Tage-Schnitt
- Aufwärtstrend = kein Seitwärts, über dem 200-Tage-Schnitt
- Abwärtstrend  = kein Seitwärts, unter dem 200-Tage-Schnitt

Signale = die bisher getesteten Tools (Tagesbasis). Bewertung je Regime gegen die Basis DES GLEICHEN Regimes
(nicht gegen alle Tage) und getrennt in zwei Hälften: «funktioniert» nur, wenn in beiden Hälften besser.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RANGE_DAYS = 45
RANGE_MAX = 0.25
REGIMES = ("Akkumulation", "Verteilung", "Aufwärtstrend", "Abwärtstrend")
REGIME_COLOR = {"Akkumulation": "#4a90e2", "Verteilung": "#fab219", "Aufwärtstrend": "#1baf7a",
                "Abwärtstrend": "#e34948"}
HALVES = (("2018", "2021"), ("2022", None))
MIN_N = 8           # Episoden gesamt
MIN_HALF = 3        # Episoden je Hälfte
GAP = 10            # neue Episode erst nach 10 Tagen ohne Signal

# key: (Name, Richtung, Horizont Tage, Beschreibung)
SIGNALS = {
    "boden_fund": ("F&G < 20 + Funding negativ", "Long", 30, "Angst + Shorts zahlen"),
    "fg_low": ("Fear & Greed < 20", "Long", 30, "Extreme Angst"),
    "fg_high": ("Fear & Greed > 75", "Short", 30, "Extreme Gier"),
    "gier_cvd": ("F&G > 70 + Spot-CVD 14 T. negativ", "Short", 30, "Gier, aber Verkäufer dominieren"),
    "cvd_div": ("Kurs 7 T. < −5 % + Spot-CVD 14 T. positiv", "Long", 7, "Kurs fällt, Käufer kaufen"),
    "fund_hot": ("Funding 7 T. > 90. Perzentil", "Short", 30, "Longs überhebelt"),
    "out_spike": ("Abfluss-Spike (Netto-Fluss z ≤ −2)", "Long", 7, "BTC verlassen die Börsen"),
    "panik_in": ("Panik-Zufluss (> 99. Perzentil 2 J.)", "Long", 30, "Kapitulation"),
    "trend_flip": ("Kurs kreuzt 200-T.-Schnitt nach oben", "Long", 30, "Trendwechsel"),
}


def regime(close: pd.Series) -> pd.Series:
    ma = close.rolling(200, min_periods=150).mean()
    span = close.rolling(RANGE_DAYS).max() / close.rolling(RANGE_DAYS).min() - 1
    side = span < RANGE_MAX
    up = close > ma
    r = np.select([side & ~up, side & up, ~side & up, ~side & ~up], list(REGIMES), default="")
    return pd.Series(r, index=close.index).where(ma.notna() & span.notna(), "")


def build(bt: pd.DataFrame, cm: pd.DataFrame | None = None) -> pd.DataFrame:
    """bt: Boden-&-Top-Tabelle (close, delta, fg, funding; Index d). cm: Coin-Metrics-Flüsse (optional)."""
    d = bt[["close", "delta", "fg", "funding"]].copy()
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    c = d["close"]
    d["regime"] = regime(c)
    d["cvd14"] = d["delta"].rolling(14, min_periods=10).sum()
    d["fund7"] = d["funding"].rolling(7, min_periods=3).mean()
    ma = c.rolling(200, min_periods=150).mean()
    s = {}
    s["boden_fund"] = (d["fg"] < 20) & (d["funding"] < 0)
    s["fg_low"] = d["fg"] < 20
    s["fg_high"] = d["fg"] > 75
    s["gier_cvd"] = (d["fg"] > 70) & (d["cvd14"] < 0)
    s["cvd_div"] = (c.pct_change(7) < -0.05) & (d["cvd14"] > 0)
    s["fund_hot"] = d["fund7"] > d["fund7"].rolling(365, min_periods=180).quantile(0.9)
    s["trend_flip"] = (c > ma) & (c.shift(1) <= ma.shift(1))
    if cm is not None and len(cm):
        cm = cm.copy()
        cm.index = pd.to_datetime(cm.index).tz_localize(None).normalize()
        cm = cm.reindex(d.index)
        net = cm["FlowInExNtv"] - cm["FlowOutExNtv"]
        r = net.rolling(365, min_periods=180)
        z = (net - r.mean()) / r.std()
        s["out_spike"] = z <= -2
        s["panik_in"] = cm["FlowInExNtv"] > cm["FlowInExNtv"].rolling(730, min_periods=365).quantile(0.99).shift(1)
        d["flows_until"] = net.last_valid_index()
    for k, v in s.items():
        v = v.fillna(False).astype(bool)
        d[f"sig_{k}"] = v
        d[f"start_{k}"] = v & ~v.shift(1, fill_value=False).rolling(GAP, min_periods=1).max().astype(bool)
    for h in (7, 30):
        d[f"f{h}"] = c.shift(-1 - h) / c.shift(-1) - 1           # Einstieg am Folgetag
    return d


def _edge(e: pd.Series, base: pd.Series, side: str) -> tuple[float, float, float, float]:
    """(Trefferquote, Ø Rendite in Signalrichtung, Basis-Trefferquote, Basis-Ø) – Short: Rendite umgedreht."""
    sg = 1 if side == "Long" else -1
    e, base = e.dropna() * sg, base.dropna() * sg
    if len(e) == 0:
        return np.nan, np.nan, float((base > 0).mean()) if len(base) else np.nan, \
            float(base.mean()) if len(base) else np.nan
    return float((e > 0).mean()), float(e.mean()), float((base > 0).mean()), float(base.mean())


def matrix(d: pd.DataFrame) -> pd.DataFrame:
    """Jedes Signal × jedes Regime (+ «alle»): n, Treffer, Ø, Basis, je Hälfte, Urteil."""
    rows = []
    for k, (name, side, h, _desc) in SIGNALS.items():
        if f"start_{k}" not in d:
            continue
        for rg in ("alle",) + REGIMES:
            mrg = d["regime"].ne("") if rg == "alle" else d["regime"].eq(rg)
            st_ = d[f"start_{k}"] & mrg
            hit, avg, bhit, bavg = _edge(d.loc[st_, f"f{h}"], d.loc[mrg, f"f{h}"], side)
            halves, ok = [], True
            for a, b in HALVES:
                dd = d.loc[a:b] if b else d.loc[a:]
                m2 = dd["regime"].ne("") if rg == "alle" else dd["regime"].eq(rg)
                s2 = dd[f"start_{k}"] & m2
                hh, aa, bh, ba = _edge(dd.loc[s2, f"f{h}"], dd.loc[m2, f"f{h}"], side)
                n2 = int(s2.sum())
                halves.append((n2, aa - ba if n2 else np.nan))
                ok &= n2 >= MIN_HALF and np.isfinite(aa) and aa > ba and hh > bh
            n = int(st_.sum())
            verdict = ("✅ funktioniert" if ok and n >= MIN_N else
                       "– zu wenig Fälle" if n < MIN_N or min(x[0] for x in halves) < MIN_HALF else
                       "❌ kein Vorteil")
            rows.append({"Signal": name, "Richtung": side, "Horizont": f"{h} T.", "Regime": rg, "Fälle": n,
                         "Treffer": hit, "Treffer normal": bhit, "Ø in Richtung": avg, "Ø normal": bavg,
                         "Vorteil 2018–21": halves[0][1], "Vorteil 2022–heute": halves[1][1], "Urteil": verdict,
                         "key": k})
    return pd.DataFrame(rows)


def now(d: pd.DataFrame) -> dict:
    t = d["regime"].replace("", np.nan).last_valid_index()
    since = t
    rg = d.at[t, "regime"]
    run = d.loc[:t, "regime"]
    chg = run.ne(rg)
    if chg.any():
        since = chg[chg].index[-1] + pd.Timedelta(days=1)
    active = {k: bool(d.loc[max(t - pd.Timedelta(days=GAP), d.index[0]):t, f"sig_{k}"].any())
              for k in SIGNALS if f"sig_{k}" in d}
    return {"t": t, "regime": rg, "since": since, "active": active}
