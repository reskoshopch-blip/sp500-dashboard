"""Lange Historie (bis 2 Jahre) für das Audit: baut die Signale aller 1h- und 4h-Modelle genau wie die Reiter,
nur ohne Oberfläche. Liegt bewusst NICHT in konsens.py, damit der Freeze-Fingerabdruck der Regeln gleich bleibt."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.crypto import konsens as ks

HEAT_CHUNK = 2000     # Heatmap blockweise (sonst O(n²) und mehrere 100 MB)
HEAT_WARM = 720       # Vorlauf je Block = Lebensdauer eines Levels → Ergebnis wie am Stück


def _px(tf: str, days: int, end_ms: int | None = None) -> pd.DataFrame:
    from src.crypto.btc_signal import fetch_klines
    kl = fetch_klines("BTCUSDT", days, None, end_ms, tf)
    kl["ts"] = pd.to_datetime(kl["ts"], utc=True)
    return kl.set_index("ts")[["open", "high", "low", "close", "quote_volume"]]


def heatmap_long(px: pd.DataFrame, chunk: int = HEAT_CHUNK, warm: int = HEAT_WARM) -> pd.DataFrame:
    frames = []
    for s in range(0, len(px), chunk):
        a = max(s - warm, 0)
        sub = px.iloc[a:s + chunk]
        if len(sub) < 50:
            continue
        frames.append(ks.liq_heatmap(sub)["frame"].iloc[s - a:])
    return ks.heatmap_signal(pd.concat(frames)) if frames else pd.DataFrame()


def _try(errors: dict, name: str, fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        errors[name] = str(exc)[:200]
        return None


def build_1h(days: int = 730, key: str | None = None, bt: pd.DataFrame | None = None) -> dict:
    """Alle 1h-Modelle + Safe Trades über `days` Tage. Gibt {series, safe, errors, px}."""
    bars = days * 24
    err: dict = {}
    px = _px("1h", days)
    ohlc = px[["open", "high", "low", "close"]]
    series: dict = {}
    inp = _try(err, "Hyblock OI/Volumen/Liqs", lambda: ks.hyblock_inputs("1h", bars, key))
    if inp is not None and {"oi_delta", "vol_delta", "liq_long"} <= set(inp.columns):
        series["kapitulation_1h"] = ks.kapitulation(inp.join(ohlc, how="inner"))
    if inp is not None and "mo_total" in inp and "liq_long" in inp:
        series["flush_1h"] = ks.flush(inp.join(ohlc, how="inner"))
    elif inp is not None:
        err["Modell 9 Flush"] = "Market-Order-Anzahl fehlt"
    ob = _try(err, "Orderbuch", lambda: ks.orderbook_inputs("1h", bars, key))
    if ob is not None and "ba_ratio" in ob:
        series["orderbuch_1h"] = ks.orderbuch(ob).join(ohlc, how="inner")
    cvd = _try(err, "CVD", lambda: ks.cvd_inputs("1h", bars, key))
    if cvd is not None and len(cvd):
        raw = cvd.join(ohlc, how="inner")
        series["cvd_div_1h"] = ks.cvd_divergenz(raw, raw["close"], raw["low"], raw["high"])
        if "vd_retail" in cvd and "vd_whale" in cvd:
            d = ks.cvd_divergenz(raw, raw["close"], raw["low"], raw["high"])
            series["cvdrsi_1h"] = d.assign(sig_short=d["re_short"], sig_long=False)
    liq = _try(err, "Liquidation-Levels", lambda: ks.liqlevel_inputs("1h", bars, key))
    if liq is not None and len(liq):
        series["liqlevels_1h"] = ks.liqlevels(liq).join(ohlc, how="inner")
    series["umr_1h"] = ks.umr(ohlc)
    if bt is not None and len(bt):
        series["bodentop_1h"] = ks.bodentop_hourly(ohlc, bt)
    # Heatmap (Model 8) seit 06.12.2026 nicht mehr im Konsens → nicht mehr berechnet
    safe = None
    if cvd is not None and len(cvd):
        safe = ks.safe_trades(cvd, ohlc, liq, bt)
    active = {m.key for m in ks.models_for("1h")}
    series = {k: v for k, v in series.items() if k in active}
    return {"series": series, "safe": safe, "errors": err, "px": ohlc}


def build_4h(days: int = 730, key: str | None = None) -> dict:
    err: dict = {}
    px = _px("4h", days)[["open", "high", "low", "close"]]
    inp = _try(err, "Hyblock 4h", lambda: ks.inputs_4h(days * 6, key))
    series = {}
    if inp is not None:
        j = px.join(inp, how="left")
        for m in ks.models_for("4h"):
            d = _try(err, m.name, lambda m=m: ks.signals_4h(m.key, j))
            if d is not None and not d["val"].isna().all():
                series[m.key] = d
            elif d is not None:
                err[m.name] = "keine Daten von Hyblock"
    return {"series": series, "errors": err, "px": px}


def cut(res: dict, t: pd.Timestamp | None) -> dict:
    """Replay: nur Daten bis zum Zeitpunkt."""
    if t is None or res is None:
        return res
    out = dict(res)
    out["series"] = {k: v[v.index <= t] for k, v in res["series"].items()}
    if res.get("safe") is not None:
        out["safe"] = res["safe"][res["safe"].index <= t]
    return out


def coverage(res: dict) -> pd.DataFrame:
    rows = []
    for k, v in res["series"].items():
        ok = v.dropna(how="all")
        rows.append({"Modell": k, "von": ok.index.min(), "bis": ok.index.max(), "Kerzen": len(ok),
                     "Long-Signale (Std.)": int(v["sig_long"].sum()) if "sig_long" in v else 0,
                     "Short-Signale (Std.)": int(v["sig_short"].sum()) if "sig_short" in v else 0})
    return pd.DataFrame(rows)


__all__ = ["build_1h", "build_4h", "heatmap_long", "cut", "coverage", "np"]
