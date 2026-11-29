"""Rohstoff-Inflationsdruck: python -m src.geo.commodities

Weizen, Mais, Sojabohnen, Kaffee, Zucker, Lebendrind (Nahrung), WTI, Brent, Benzin (RBOB), Heizöl/Diesel,
Erdgas (Energie) und Kupfer (Industrie) als Frühindikator für Inflation: Steigen sie stark gegenüber dem Vorjahr,
kommt der Druck mit einigen Monaten Verzögerung in den Konsumentenpreisen an.

* Je Rohstoff: Veränderung zum Vorjahr (252 Handelstage) und 3-Monats-Momentum.
* Inflationsdruck-Index 0–100: gewichteter Schnitt der Vorjahresveränderungen (Energie 45 %, Nahrung 40 %,
  Kupfer 15 %), als Perzentil der letzten 10 Jahre.
* Test: Was machten 10-jährige US-Rendite (^TNX), Gold und S&P 500 in den 3 Monaten nach hohem bzw. tiefem Druck?
Kurse: Yahoo Finance (Futures, fortlaufender Kontrakt). Ergebnis: data/geo/commodities_*.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.config import get_settings
from src.ml.prices import fetch_prices, load_prices
from src.utils import atomic_write_text

COMMODITIES = {
    "ZW=F": ("Weizen", "Nahrung"), "ZC=F": ("Mais", "Nahrung"), "ZS=F": ("Sojabohnen", "Nahrung"),
    "KC=F": ("Kaffee", "Nahrung"), "SB=F": ("Zucker", "Nahrung"), "LE=F": ("Lebendrind", "Nahrung"),
    "CL=F": ("Rohöl WTI", "Energie"), "BZ=F": ("Rohöl Brent", "Energie"), "RB=F": ("Benzin (RBOB)", "Energie"),
    "HO=F": ("Heizöl / Diesel", "Energie"), "NG=F": ("Erdgas", "Energie"), "HG=F": ("Kupfer", "Industrie"),
}
GROUP_W = {"Energie": 0.45, "Nahrung": 0.40, "Industrie": 0.15}
MARKETS = {"^TNX": "10J-Rendite USA", "GC=F": "Gold", "^GSPC": "S&P 500"}
SUBDIR = "commodity_prices"
START = "2000-01-01"
YOY, MOM = 252, 63


def geo_dir():
    d = get_settings().data_dir / "geo"
    d.mkdir(parents=True, exist_ok=True)
    return d


def build(px: dict[str, pd.Series]) -> tuple[pd.DataFrame, pd.DataFrame]:
    have = [t for t in COMMODITIES if t in px]
    close = pd.DataFrame({t: px[t] for t in have}).sort_index().ffill(limit=5)
    yoy = close / close.shift(YOY) - 1
    yoy = yoy.clip(-0.8, 3.0)                              # Ausreisser (z.B. negativer Ölpreis 2020) begrenzen
    groups = {}
    for g in GROUP_W:
        cols = [t for t in have if COMMODITIES[t][1] == g]
        if cols:
            groups[g] = yoy[cols].mean(axis=1)
    gdf = pd.DataFrame(groups)
    w = pd.Series({g: GROUP_W[g] for g in gdf.columns})
    raw = (gdf * w).sum(axis=1, min_count=1) / gdf.notna().mul(w).sum(axis=1).replace(0, np.nan)
    score = raw.rolling(2520, min_periods=504).apply(lambda a: (a[:-1] < a[-1]).mean() * 100 if len(a) > 1
                                                     else np.nan, raw=True)
    d = pd.DataFrame({"raw": raw, "score": score}).join(gdf.add_prefix("g_"))
    for t, name in MARKETS.items():
        if t in px:
            s = px[t].reindex(d.index).ffill(limit=5)
            d[f"m_{t}"] = s
            d[f"f_{t}"] = (s.shift(-MOM) - s) if t == "^TNX" else (s.shift(-MOM) / s - 1)
    table = pd.DataFrame({
        "Rohstoff": [COMMODITIES[t][0] for t in have], "Gruppe": [COMMODITIES[t][1] for t in have],
        "Kurs": [float(close[t].dropna().iloc[-1]) for t in have],
        "Vorjahr": [float(yoy[t].dropna().iloc[-1]) if yoy[t].notna().any() else None for t in have],
        "3 Monate": [float((close[t] / close[t].shift(MOM) - 1).dropna().iloc[-1]) for t in have],
        "1 Woche": [float((close[t] / close[t].shift(5) - 1).dropna().iloc[-1]) for t in have],
        "Ticker": have})
    return d, table


def backtest(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    zones = {"Hoher Druck (Score ≥ 80)": d["score"] >= 80, "Normal (20–80)": (d["score"] > 20) & (d["score"] < 80),
             "Tiefer Druck (Score ≤ 20)": d["score"] <= 20, "Alle Tage": d["score"].notna()}
    for name, m in zones.items():
        r = {"Zustand": name, "Tage": int(m.sum())}
        for t, lab in MARKETS.items():
            col = f"f_{t}"
            if col in d:
                x = d.loc[m, col].dropna()
                r[f"{lab} 3M" + (" (Pp.)" if t == "^TNX" else "")] = float(x.mean()) if len(x) else None
        rows.append(r)
    return pd.DataFrame(rows)


def run(downloader=None) -> dict:
    s = get_settings()
    tickers = [*COMMODITIES, *MARKETS]
    info = fetch_prices(s, tickers, start=START, subdir=SUBDIR, require_benchmark=False, downloader=downloader,
                        max_age_hours=12)
    px = load_prices(s, tickers, subdir=SUBDIR, include_benchmark=False)
    d, table = build(px)
    gd = geo_dir()
    d.rename_axis("d").reset_index().to_parquet(gd / "commodities_daily.parquet", index=False)
    table.to_parquet(gd / "commodities_table.parquet", index=False)
    last = d.dropna(subset=["score"]).iloc[-1] if d["score"].notna().any() else d.iloc[-1]
    groups = {g: float(last[f"g_{g}"]) for g in GROUP_W if f"g_{g}" in d and pd.notna(last.get(f"g_{g}"))}
    meta = {"updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "score": None if pd.isna(last.get("score")) else float(last["score"]),
            "raw": None if pd.isna(last.get("raw")) else float(last["raw"]), "groups": groups,
            "date": f"{last.name:%Y-%m-%d}", "failed": info.get("failed", []),
            "backtest": backtest(d).to_dict("records")}
    atomic_write_text(gd / "commodities.json", json.dumps(meta, ensure_ascii=False, default=float))
    return meta


def main() -> int:
    try:
        m = run()
    except Exception as exc:  # noqa: BLE001
        print(f"Rohstoffe fehlgeschlagen: {exc}", file=sys.stderr)
        return 1
    print(f"Inflationsdruck {m['date']}: Score {m['score']}, Gruppen {m['groups']}, fehlend {m['failed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
