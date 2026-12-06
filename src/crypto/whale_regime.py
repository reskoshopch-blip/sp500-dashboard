"""Wal-Regime: Wer dominiert – Wale oder Retail? Hyblock «Whale vs Retail Delta» (und Whale Position Dominance)
als Regime-Filter, auf 4h-Kerzen über 2 Jahre gegen Buy & Hold und die 200-Tage-Trendregel getestet.

Regeln VORHER festgelegt (nicht optimiert):
- Glättung: Mittelwert über 3 Tage (18 Kerzen à 4 h)
- Regime Grün = geglätteter Wert > 0 (Wale dominieren) · Rot = ≤ 0 (Retail dominiert)
- Handel zur Eröffnung der nächsten Kerze, 0,1 % Kosten je Wechsel, Funding 0,01 % je 8 h in Position
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SMOOTH = 18                 # 3 Tage à 6 Kerzen
MA_BARS = 200 * 6           # 200-Tage-Schnitt auf 4h
COST = 0.001
FUND_8H = 0.0001
SHORT_PHASE_DAYS = 7        # Phasen kürzer als das gelten als Fehl-Kipper
PATHS = {
    "wvr": ("whaleRetailDelta", "whaleVsRetailDelta", "whaleVsRetail", "whaleRetailRatio"),
    "wpd": ("whalePositionDominance", "whaleDominance"),
}
PATTERNS = {"wvr": r"whale.*retail", "wpd": r"dominance"}
PREFER = {"wvr": ("whaleRetailDelta", "whaleVsRetailDelta", "delta", "value"),
          "wpd": ("whalePositionDominance", "dominance", "value")}
VARIANTS = {"wvr": "Whale vs Retail Delta", "wpd": "Whale Position Dominance", "both": "beide grün"}


def fetch(days: int = 730, key: str | None = None) -> tuple[pd.DataFrame, dict]:
    """4h-Kurse + Whale vs Retail Delta + WPD (für die App; im Container nicht erreichbar)."""
    import time

    from src.crypto import hyblock_api as hb
    from src.crypto import konsens as ks
    from src.crypto.audit_data import _px
    info: dict = {}
    px = _px("4h", days)[["open", "high", "low", "close"]]
    h = hb.Hyblock(key)
    end = int(time.time())
    start = end - days * 86400
    cols = {}
    for k, paths in PATHS.items():
        cands = list(dict.fromkeys(list(paths) + ks._catalog_find(h, PATTERNS[k])))
        for path in cands:
            for ex in (hb.PERP_EX, None):
                try:
                    d = ks._paged(h, path, "4h", start, end, exchange=ex)
                except Exception as exc:  # noqa: BLE001
                    info.setdefault(k, []).append(f"{path}/{ex}: {str(exc)[:60]}")
                    continue
                s = ks._first_num(d, PREFER[k])
                if s is not None and s.notna().sum() > 50:
                    cols[k] = s
                    info[f"{k}_path"] = f"{path} ({ex or 'ohne exchange'})"
                    break
            if k in cols:
                break
    df = px.join(pd.DataFrame(cols), how="left")
    return df, info


def regimes(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    for k in ("wvr", "wpd"):
        if k in d:
            d[f"{k}_s"] = d[k].rolling(SMOOTH, min_periods=SMOOTH // 2).mean()
            d[f"green_{k}"] = (d[f"{k}_s"] > 0).where(d[f"{k}_s"].notna())
    if "green_wvr" in d and "green_wpd" in d:
        d["green_both"] = (d["green_wvr"].fillna(False).astype(bool) & d["green_wpd"].fillna(False).astype(bool)
                           ).where(d["green_wvr"].notna() & d["green_wpd"].notna())
    c = d["close"]
    d["trend"] = (c > c.rolling(MA_BARS, min_periods=MA_BARS // 2).mean()).astype(float)
    # Rendite der NÄCHSTEN Kerze (Einstieg zur Eröffnung von t+1, Signal aus dem Schluss von t)
    d["r_next"] = (d["close"].shift(-1) / d["open"].shift(-1) - 1) if "open" in d else c.pct_change().shift(-1)
    d["f7"] = c.shift(-1 - 42) / c.shift(-1) - 1          # 7 Tage danach (42 Kerzen)
    return d


def _equity(pos: pd.Series, r: pd.Series) -> pd.Series:
    pos = pos.fillna(0)
    turn = pos.diff().abs().fillna(pos.abs())
    carry = pos.abs() * FUND_8H / 2                        # 4h = halbe Funding-Periode
    return (1 + pos * r - turn * COST - carry).cumprod()


def strategies(d: pd.DataFrame) -> pd.DataFrame:
    r = d["r_next"].fillna(0)
    out = pd.DataFrame(index=d.index)
    for v in VARIANTS:
        col = f"green_{v}"
        if col not in d or d[col].notna().sum() < 100:
            continue
        g = d[col].astype(float)
        out[f"{VARIANTS[v]}: Long/flat"] = _equity(g, r)
        out[f"{VARIANTS[v]}: Long/Short"] = _equity(g * 2 - 1, r)
    out["Trend 200 T.: Long/flat"] = _equity(d["trend"], r)
    out["Buy & Hold"] = _equity(pd.Series(1.0, index=d.index), r)
    return out


def perf(eq: pd.Series, pos: pd.Series | None = None) -> dict:
    eq = eq.dropna()
    if len(eq) < 10:
        return {}
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]) / pd.Timedelta(days=365)
    ann = np.sqrt(6 * 365)
    return {"Rendite": float(eq.iloc[-1] - 1), "Rendite p.a.": float(eq.iloc[-1] ** (1 / max(yrs, 1e-9)) - 1),
            "Sharpe": float(r.mean() / r.std() * ann) if r.std() > 0 else np.nan,
            "Max. Drawdown": float((eq / eq.cummax() - 1).min())}


def phases(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d[col].dropna().astype(bool)
    if g.empty:
        return pd.DataFrame()
    grp = (g != g.shift()).cumsum()
    rows = []
    for _, s in g.groupby(grp):
        a, b = s.index[0], s.index[-1]
        ca, cb = d.at[a, "close"], d.at[b, "close"]
        days = (b - a) / pd.Timedelta(days=1) + 1 / 6
        rows.append({"Regime": "🟢 Wale dominieren" if s.iloc[0] else "🔴 Retail dominiert", "von": a, "bis": b,
                     "Tage": round(days, 1), "BTC Start": ca, "BTC Ende": cb, "BTC Veränderung": cb / ca - 1,
                     "Fehl-Kipper": days < SHORT_PHASE_DAYS})
    return pd.DataFrame(rows)


def forward_by_regime(d: pd.DataFrame, col: str) -> pd.DataFrame:
    """7 Tage danach je Regime, beide Hälften getrennt (jede 42. Kerze → nicht überlappend)."""
    s = d.dropna(subset=[col, "f7"])
    if s.empty:
        return pd.DataFrame()
    mid = s.index[0] + (s.index[-1] - s.index[0]) / 2
    rows = []
    for lab, m in (("🟢 Wale dominieren", s[col].astype(bool)), ("🔴 Retail dominiert", ~s[col].astype(bool))):
        row = {"Regime": lab}
        for nm, part in (("alles", s), ("1. Hälfte", s[s.index < mid]), ("2. Hälfte", s[s.index >= mid])):
            x = part.loc[m.reindex(part.index), "f7"].iloc[::42]
            row[f"{nm}: Fälle"] = len(x)
            row[f"{nm}: 7 T. höher"] = (x > 0).mean() if len(x) else np.nan
            row[f"{nm}: Ø 7 T."] = x.mean() if len(x) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def current(d: pd.DataFrame, col: str) -> dict:
    g = d[col].dropna()
    if g.empty:
        return {}
    now = bool(g.iloc[-1])
    chg = g.ne(g.iloc[-1])
    since = g.index[chg.to_numpy().nonzero()[0][-1] + 1] if chg.any() else g.index[0]
    return {"green": now, "since": since, "t": g.index[-1]}
