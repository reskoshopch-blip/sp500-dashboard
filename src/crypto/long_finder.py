"""Long-Finder (BTC 4h): alle bisher gefundenen Long-Signale an einem Ort, mit Einzeltrades geprüft.
Eigene Sektion «Positionierung», mit keiner anderen Seite verbunden.

Regeln VOR dem Test festgelegt (aus den Hyblock-Vortests 08.12.2026 und früheren Audits), nicht optimiert.
4h-Kerzen: 6 Kerzen = 24 h. Einstieg Eröffnung der nächsten Kerze, feste Haltedauer, Kosten wie im Audit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.crypto import audit as au

BAR_DAY = 6
# key: (Name, Haltedauer in Kerzen, Regel, Vortest)
SIGNALS = {
    "cvd_div": ("🐋 CVD-Divergenz (Wale kaufen den Fall)", BAR_DAY,
                "Kurs 24 h ≤ −2 % UND Wal-CVD (100k–10M, Binance-Perp) 24 h > 0 → Long 1 Tag",
                "Einziges Modell, das das 2-Jahres-Audit bestanden hat (1h)"),
    "fund_drop": ("💸 Funding negativ im Fall", 3 * BAR_DAY,
                  "Funding (Binance) < 0 UND Kurs 24 h ≤ −3 % → Long 3 Tage",
                  "4h-Vortest: 1–30 Tage danach 64–67 % höher (Basis 47–50 %), nur ~58 Kerzen"),
    "crowd_short": ("👥 Masse am stärksten short", 14 * BAR_DAY,
                    "Global Accounts Long-Anteil im untersten 5 % der letzten 90 Tage → Long 14 Tage",
                    "4h-Vortest: 7–30 Tage danach 60–67 % höher"),
    "acc_drop": ("📉 Konten shorten in den Fall", 3 * BAR_DAY,
                 "Kurs 12 h ≤ −1 % UND Top Trader Accounts Long-Anteil 12 h ≤ −3 Punkte → Long 3 Tage",
                 "15m-Vortest: 3 Tage danach 78 % höher – sehr wenige Fälle (hier auf 4h nachgebildet)"),
    "mlr_low": ("⚖️ Margin Lending tief", 30 * BAR_DAY,
                "Margin Lending Ratio im untersten 10 % des Jahres → Long 30 Tage",
                "Tagesdaten: 30 Tage danach ~78 % höher"),
    "fg_fund": ("😱 Angst + negatives Funding", 30 * BAR_DAY,
                "Fear & Greed < 20 UND Funding (Tag) < 0 → Long 30 Tage",
                "Tagesdaten: 30 Tage danach 71 % höher"),
}
COMBO = ("⭐ Kombi: mindestens 2 Signale gleichzeitig", 3 * BAR_DAY,
         "Mindestens 2 der Signale oben sind in den letzten 24 h aktiv → Long 3 Tage")
PATHS = {"glob": ("globalAccounts", "globalAccount", "globalLongShortAccounts"),
         "acc": ("topTraderAccounts", "topTraderAccount", "topTradersAccounts"),
         "fund": ("fundingRate", "funding", "fundingRates"),
         "pos": ("topTraderPositions", "topTraderPosition", "topTradersPositions")}
PATTERNS = {"glob": r"global.*account", "acc": r"top.?trader.*account", "fund": r"funding",
            "pos": r"top.?trader.*position"}


def _pick(d: pd.DataFrame, prefer: tuple[str, ...]):
    for n in prefer:
        for c in d.columns:
            if str(c) == n:
                return c
    for n in prefer:
        for c in d.columns:
            if n.lower() in str(c).lower() and "short" not in str(c).lower() and "predict" not in str(c).lower():
                return c
    return None


def _series(h, ks, hb, k: str, tf: str, start: int, end: int, info: dict) -> pd.Series | None:
    from src.crypto import positioning as ps
    prefer = ("fundingRate", "actual", "funding", "rate", "value") if k == "fund" else ps.PREFER
    for path in list(dict.fromkeys(list(PATHS[k]) + ks._catalog_find(h, PATTERNS[k]))):
        for ex in dict.fromkeys((hb.PERP_EX, None)):
            try:
                d = ks._paged(h, path, tf, start, end, exchange=ex)
            except Exception as exc:  # noqa: BLE001
                info.setdefault(f"{k}_versuche", []).append(f"{path}/{ex}: {str(exc)[:90]}")
                if "404" in str(exc):
                    break
                continue
            if d is None or d.empty:
                continue
            col = _pick(d, prefer)
            if col is None:
                info.setdefault(f"{k}_versuche", []).append(f"{path}: Spalten {list(d.columns)[:8]}")
                continue
            s = pd.to_numeric(d[col], errors="coerce")
            if k != "fund":
                s = ps._to_long_pct(s, str(col))
            if s.notna().sum() > 100:
                info[f"{k}_quelle"] = f"{path} ({ex or 'ohne exchange'}), Feld «{col}»"
                return s
    return None


def fetch(days: int = 730, key: str | None = None) -> tuple[pd.DataFrame, dict]:
    """4h-Kurse + Hyblock (Wal-CVD, Funding, Global/Top-Trader-Accounts) + Margin Lending + Fear & Greed."""
    import time

    import httpx

    from src.crypto import boden_top as bt
    from src.crypto import hyblock_api as hb
    from src.crypto import konsens as ks
    from src.crypto import margin_lending as ml
    from src.crypto.btc_signal import fetch_klines
    info: dict = {}
    kl = fetch_klines("BTCUSDT", days, None, None, "4h")
    df = pd.DataFrame({c: kl[c].to_numpy(float) for c in ("open", "high", "low", "close")},
                      index=pd.to_datetime(kl["ts"], utc=True))
    df = df[~df.index.duplicated(keep="last")].sort_index()
    try:
        cv = ks.cvd_inputs("4h", days * BAR_DAY, key)
        if "vd_whale" in cv:
            df = df.join(cv[["vd_whale"]], how="left")
    except Exception as exc:  # noqa: BLE001
        info["cvd"] = str(exc)[:200]
    h = hb.Hyblock(key)
    try:
        end = int(time.time())
        for k in ("fund", "glob", "acc"):
            s = _series(h, ks, hb, k, "4h", end - days * 86400, end, info)
            if s is not None:
                df = df.join(s.groupby(level=0).last().rename(k), how="left")
    finally:
        h.close()
    for k in ("fund", "glob", "acc"):
        if k in df:
            df[k] = df[k].ffill(limit=3)
    day = df.index.tz_convert(None).normalize()
    try:
        mlr, _c, mi = ml.fetch(days + 400, key)
        pct = mlr.rolling(365, min_periods=180).rank(pct=True).mul(100).shift(1)   # Wert vom Vortag
        df["mlr_pct"] = pct.reindex(day).to_numpy()
        info["mlr_quelle"] = mi.get("path")
    except Exception as exc:  # noqa: BLE001
        info["margin_lending"] = str(exc)[:200]
    try:
        with httpx.Client(timeout=20) as c:
            fg = bt.fetch_fng(c).shift(1)                                         # Wert vom Vortag
        df["fg"] = fg.reindex(day).to_numpy()
    except Exception as exc:  # noqa: BLE001
        info["fear_greed"] = str(exc)[:200]
    return df, info


def build(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    c = d["close"]
    d["ret24"] = c / c.shift(BAR_DAY) - 1
    d["ret12"] = c / c.shift(3) - 1
    nan = pd.Series(np.nan, index=d.index)
    col = lambda k: d[k] if k in d else nan  # noqa: E731
    d["whale24"] = col("vd_whale").rolling(BAR_DAY, min_periods=BAR_DAY).sum()
    d["acc12"] = col("acc") - col("acc").shift(3)
    d["glob_pct"] = col("glob").rolling(90 * BAR_DAY, min_periods=30 * BAR_DAY).rank(pct=True) * 100
    fund_day = col("fund").groupby(d.index.tz_convert(None).normalize()).transform("mean")
    s = {
        "cvd_div": (d["ret24"] <= -0.02) & (d["whale24"] > 0),
        "fund_drop": (col("fund") < 0) & (d["ret24"] <= -0.03),
        "crowd_short": d["glob_pct"] <= 5,
        "acc_drop": (d["ret12"] <= -0.01) & (d["acc12"] <= -3),
        "mlr_low": col("mlr_pct") <= 10,
        "fg_fund": (col("fg") < 20) & (fund_day.shift(BAR_DAY) < 0),
    }
    for k, v in s.items():
        d[f"sig_{k}"] = v.fillna(False).astype(bool)
    recent = pd.DataFrame({k: d[f"sig_{k}"].rolling(BAR_DAY, min_periods=1).max() for k in SIGNALS})
    d["score"] = recent.sum(axis=1).astype(int)
    d["sig_combo"] = d["score"] >= 2
    return d


def _hold_txt(bars: int) -> str:
    return f"{bars / BAR_DAY:.0f} Tag(e)"


def stats(d: pd.DataFrame) -> pd.DataFrame:
    px = d[["open", "high", "low", "close"]].dropna()
    if len(px) < 50:
        return pd.DataFrame()
    mid = px.index[0] + (px.index[-1] - px.index[0]) / 2
    days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1)
    rows = []
    for k, (name, hold, _r, *_x) in list(SIGNALS.items()) + [("combo", COMBO)]:
        tr = au.trades(d[f"sig_{k}"].reindex(px.index).fillna(False), px, "Long", hold)
        r = au.metrics(tr, days)
        r["p vs. Zufall"], r["Ø Zufall"] = au.random_p(px, "Long", hold, r["Trades"], r.get("Ø netto", np.nan))
        h1 = tr.loc[tr["Signal"] < mid, "netto"] if len(tr) else pd.Series(dtype=float)
        h2 = tr.loc[tr["Signal"] >= mid, "netto"] if len(tr) else pd.Series(dtype=float)
        n, p, avg = r["Trades"], r.get("p vs. Zufall", np.nan), r.get("Ø netto", np.nan)
        both = len(h1) >= 2 and len(h2) >= 2 and h1.mean() > 0 and h2.mean() > 0
        if n < 6:
            verdict = "– zu wenig Fälle"
        elif both and np.isfinite(p) and p < 0.05 and avg > 0:
            verdict = "✅ funktioniert" if n >= 15 else "🟡 stark, aber wenige Fälle"
        elif both and avg > 0:
            verdict = "🟡 positiv, nicht signifikant"
        else:
            verdict = "❌ kein Vorteil"
        rows.append({"Signal": name, "Halten": _hold_txt(hold), "Trades": n, "Treffer": r.get("Trefferquote"),
                     "KI 95 % von": r.get("KI 95 % von"), "KI 95 % bis": r.get("KI 95 % bis"), "Ø netto": avg,
                     "Ø Zufall": r.get("Ø Zufall"), "p vs. Zufall": p,
                     "1. Hälfte Ø": h1.mean() if len(h1) else np.nan, "2. Hälfte Ø": h2.mean() if len(h2) else np.nan,
                     "Trades 1./2.": f"{len(h1)}/{len(h2)}", "Profit Factor": r.get("Profit Factor"),
                     "Max. Drawdown": r.get("Max. Drawdown"), "Urteil": verdict, "key": k})
    return pd.DataFrame(rows)


def trades(d: pd.DataFrame, key: str) -> pd.DataFrame:
    hold = COMBO[1] if key == "combo" else SIGNALS[key][1]
    px = d[["open", "high", "low", "close"]].dropna()
    return au.trades(d[f"sig_{key}"].reindex(px.index).fillna(False), px, "Long", hold)


def status(d: pd.DataFrame) -> dict:
    if d.empty:
        return {}
    last = d.iloc[-BAR_DAY:]
    act = {k: (last[f"sig_{k}"][last[f"sig_{k}"]].index[-1] if last[f"sig_{k}"].any() else None) for k in SIGNALS}
    avail = {"cvd_div": "vd_whale", "fund_drop": "fund", "crowd_short": "glob", "acc_drop": "acc",
             "mlr_low": "mlr_pct", "fg_fund": "fg"}
    ok = {k: (c in d and d[c].notna().any()) for k, c in avail.items()}
    return {"t": d.index[-1], "active": act, "available": ok, "score": int(d["score"].iloc[-1]),
            "row": d.iloc[-1]}


# ---------------------------------------------------------------- Höherer Zeitrahmen (Tageschart), NICHT in der Kombi
HTF = {"long": ("🟢 stark: Bid/Ask Spot 0–10 % > 0,6", "Long", 0.6),
       "short": ("🔴 stark: Bid/Ask Spot 0–10 % < −0,45", "Short", -0.45),
       "long_w": ("🟩 klein: Bid/Ask Spot 0–10 % > 0,4", "Long", 0.4),
       "short_w": ("🟥 klein: Bid/Ask Spot 0–10 % < −0,2", "Short", -0.2)}
# «klein» = die schwächeren Schwellen aus dem Tages-Konsens (dort seit Wochen fest) – nicht neu gesucht
HTF_HOLDS = (3, 7)


def fetch_htf(days: int = 730, key: str | None = None) -> pd.DataFrame:
    """Tageskerzen + Bid/Ask-Ratio Binance Spot, Tiefe 0–10 % (wie Jonas' Hyblock-Chart)."""
    from src.crypto import konsens as ks
    from src.crypto.btc_signal import fetch_klines
    kl = fetch_klines("BTCUSDT", days, None, None, "1d")
    px = pd.DataFrame({c: kl[c].to_numpy(float) for c in ("open", "high", "low", "close")},
                      index=pd.DatetimeIndex(pd.to_datetime(kl["ts"], utc=True)).floor("D"))
    ob = ks.orderbook_inputs("1d", days, key, None, "0,10", False)
    ob.index = pd.DatetimeIndex(pd.to_datetime(ob.index, utc=True)).floor("D")
    px = px[~px.index.duplicated(keep="last")]
    return px.join(ob[~ob.index.duplicated(keep="last")][["ba_ratio"]], how="left")


def build_htf(df: pd.DataFrame) -> pd.DataFrame:
    """Signal am Tagesschluss (Ratio des abgeschlossenen Tages), Einstieg am nächsten Tag."""
    d = df.copy()
    for k, (_n, side, thr) in HTF.items():
        d[f"htf_{k}"] = ((d["ba_ratio"] > thr) if side == "Long" else (d["ba_ratio"] < thr)).fillna(False)
    return d


def htf_stats(d: pd.DataFrame) -> pd.DataFrame:
    px = d[["open", "high", "low", "close"]].dropna()
    if len(px) < 60:
        return pd.DataFrame()
    days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1)
    rows = []
    for k, (name, side, _thr) in HTF.items():
        for hold in HTF_HOLDS:
            tr = au.trades(d[f"htf_{k}"].reindex(px.index).fillna(False), px, side, hold)
            r = au.metrics(tr, days)
            p, z = au.random_p(px, side, hold, r["Trades"], r.get("Ø netto", np.nan))
            rows.append({"Signal": name, "Richtung": side, "Halten": f"{hold} Tage", "Trades": r["Trades"],
                         "Treffer": r.get("Trefferquote"), "Ø netto": r.get("Ø netto"), "Ø Zufall": z,
                         "p vs. Zufall": p,
                         "Urteil": "– zu wenig Fälle" if r["Trades"] < 8 else
                         ("✅ besser als Zufall" if np.isfinite(p) and p < 0.05 and r.get("Ø netto", 0) > 0
                          else "❌ kein Vorteil")})
    return pd.DataFrame(rows)


# Forward-Test der 4h-Kombi (eingefroren 08.12.2026, siehe src/crypto/forward.py)
FWD_HASH = "77e74fd9d3ff"   # Fingerabdruck von build() + SIGNALS + COMBO beim Einfrieren
