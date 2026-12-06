"""Merkmal-Labor: neue Kandidaten für das BTC-ML-Modell streng prüfen, bevor sie rein dürfen.

Ablauf je Kandidat (Tageswerte):
1. Begründung steht fest (CANDIDATES), zwei Formen je Kandidat: Niveau (z gegen 365 T.) und Veränderung 30 T.
2. Alle Werte um 1 Tag verzögert (Veröffentlichung), nur Vergangenheit.
3. Rangkorrelation (IC) mit der BTC-Rendite 7 / 30 Tage danach UND mit dem Risiko (Schwankung 30 T. danach),
   nicht überlappend, getrennt in zwei Hälften → «stabil» nur bei gleichem Vorzeichen und |IC| ≥ 0,05 in beiden.
4. Walk-Forward: Basismodell (Kurs + Sentiment) mit und ohne Kandidat → bringt er Out-of-Sample etwas?
"""
from __future__ import annotations

import io
import time

import httpx
import numpy as np
import pandas as pd
from scipy import stats

from src.crypto import btc_ml as ml

UA = {"User-Agent": "sp500-dashboard research (private use)"}
MIN_IC = 0.05
P_MAX = 0.005      # gemessen: reines Rauschen besteht so in 0,8 % der Tests (nur Hälften: 20,6 %, p<0,05: 4,4 %)
N_SHIFT = 1000

# key: (Name, Begründung, erwartete Richtung für Rendite: +1 hoch = bullisch, −1 hoch = bärisch, 0 offen)
CANDIDATES = {
    "wiki": ("Wikipedia-Aufrufe «Bitcoin»", "Retail-Aufmerksamkeit: viel Interesse = Euphorie, oft nahe Tops", -1),
    "stable": ("Stablecoin-Menge (alle, USD)", "Neues Geld, das bereitsteht, um Krypto zu kaufen", +1),
    "vix": ("VIX (Angst-Index US-Aktien)", "Erwartete Schwankung: hohe Angst oft nahe Böden, auch bei BTC", +1),
    "nasdaq": ("Nasdaq Composite", "Risikoappetit an den Aktienmärkten", +1),
    "dollar": ("US-Dollar-Index (breit)", "Starker Dollar = weniger Liquidität für riskante Anlagen", -1),
    "realyield": ("Realzins 10 J. (TIPS)", "Höhere Realzinsen machen zinslose Anlagen unattraktiver", -1),
    "m2us": ("US-Geldmenge M2", "Mehr Geld im System → steigende Vermögenspreise (These: ~70 T. Vorlauf)", +1),
    "netliq": ("Fed Net Liquidity", "Fed-Bilanz − Staatskonto (TGA) − Reverse Repo: verfügbare Dollar-Liquidität", +1),
}
LEAD_DAYS = 70          # vorher festgelegt: die bekannte These «M2 läuft BTC ~10 Wochen voraus»
LEAD_KEYS = ("m2us", "netliq")
RELEASE_LAG = {"m2us": 55}   # Monatswert (Datum = Monatsanfang) erscheint erst ~4 Wochen nach Monatsende
FRED = {"nasdaq": "NASDAQCOM", "dollar": "DTWEXBGS", "realyield": "DFII10", "vix": "VIXCLS"}
STOOQ = {"nasdaq": "^ndq", "dollar": "dx.f", "vix": "^vix"}     # Ausweich, wenn FRED nicht antwortet
# Deribit DVOL wäre besser, sperrt aber US-Server (Streamlit Cloud) mit 403 → nicht nutzbar.


# ───────────────────────────── Datenquellen ─────────────────────────────
def _wiki(c: httpx.Client) -> pd.Series:
    end = pd.Timestamp.now().strftime("%Y%m%d")
    r = c.get("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
              f"Bitcoin/daily/20150701/{end}")
    r.raise_for_status()
    items = r.json()["items"]
    return pd.Series({pd.to_datetime(x["timestamp"][:8]): float(x["views"]) for x in items})


def _stable(c: httpx.Client) -> pd.Series:
    r = c.get("https://stablecoins.llama.fi/stablecoincharts/all")
    r.raise_for_status()
    out = {}
    for x in r.json():
        v = x.get("totalCirculatingUSD") or x.get("totalCirculating") or {}
        tot = sum(float(y) for y in v.values()) if isinstance(v, dict) else float(v or 0)
        if tot > 0:
            out[pd.to_datetime(int(x["date"]), unit="s").normalize()] = tot
    return pd.Series(out)


def _dvol(c: httpx.Client) -> pd.Series:
    out, end = {}, int(time.time() * 1000)
    start_all = int(pd.Timestamp("2021-03-24").timestamp() * 1000)
    while end > start_all:
        start = max(start_all, end - 900 * 86400_000)
        r = c.get("https://www.deribit.com/api/v2/public/get_volatility_index_data",
                  params={"currency": "BTC", "start_timestamp": start, "end_timestamp": end, "resolution": "1D"})
        r.raise_for_status()
        data = r.json().get("result", {}).get("data", [])
        if not data:
            break
        for row in data:                                  # [ts, open, high, low, close]
            out[pd.to_datetime(int(row[0]), unit="ms").normalize()] = float(row[4])
        end = start - 1
    return pd.Series(out)


def _fred(c: httpx.Client, sid: str) -> pd.Series:
    last = None
    for _ in range(3):
        try:
            r = c.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": sid},
                      timeout=httpx.Timeout(90, connect=20))
            r.raise_for_status()
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2)
    else:
        raise last
    d = pd.read_csv(io.StringIO(r.text))
    d.columns = ["date", "v"]
    d["v"] = pd.to_numeric(d["v"], errors="coerce")
    return d.dropna().set_index(pd.to_datetime(d.dropna()["date"]))["v"]


def _stooq(c: httpx.Client, sym: str) -> pd.Series:
    r = c.get("https://stooq.com/q/d/l/", params={"s": sym, "i": "d"}, timeout=httpx.Timeout(60, connect=20))
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    if "Close" not in d:
        raise ValueError("Stooq: keine Daten")
    return pd.Series(pd.to_numeric(d["Close"], errors="coerce").to_numpy(), index=pd.to_datetime(d["Date"])).dropna()


def _netliq(c: httpx.Client) -> pd.Series:
    """WALCL (Mio. $, Mi.) − WTREGEN (Mrd. $, Mi.) − RRPONTSYD (Mrd. $, täglich) in Mrd. $."""
    walcl = _fred(c, "WALCL") / 1000
    tga = _fred(c, "WTREGEN")
    rrp = _fred(c, "RRPONTSYD")
    ix = pd.date_range(walcl.index.min(), max(walcl.index.max(), rrp.index.max()), freq="D")
    d = pd.DataFrame({"w": walcl, "t": tga, "r": rrp}).reindex(ix).ffill()
    d["r"] = d["r"].fillna(0)
    return (d["w"] - d["t"] - d["r"]).dropna()


def fetch_all() -> tuple[pd.DataFrame, dict]:
    err, cols = {}, {}
    with httpx.Client(timeout=40, follow_redirects=True, headers=UA) as c:
        for k, fn in (("wiki", lambda: _wiki(c)), ("stable", lambda: _stable(c))):
            try:
                cols[k] = fn()
            except Exception as exc:  # noqa: BLE001
                err[CANDIDATES[k][0]] = str(exc)[:150]
        for k, fn in (("m2us", lambda: _fred(c, "M2SL")), ("netliq", lambda: _netliq(c))):
            try:
                ser = fn()
                if k in RELEASE_LAG:
                    ser.index = ser.index + pd.Timedelta(days=RELEASE_LAG[k])
                cols[k] = ser
            except Exception as exc:  # noqa: BLE001
                err[CANDIDATES[k][0]] = str(exc)[:150]
        for k, sid in FRED.items():
            try:
                cols[k] = _fred(c, sid)
            except Exception as exc:  # noqa: BLE001
                if k in STOOQ:
                    try:
                        cols[k] = _stooq(c, STOOQ[k])
                        continue
                    except Exception as exc2:  # noqa: BLE001
                        exc = f"FRED: {str(exc)[:60]} · Stooq: {str(exc2)[:60]}"
                err[CANDIDATES[k][0]] = str(exc)[:160]
    df = pd.DataFrame(cols).sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df, err


# ───────────────────────────── Prüfung ─────────────────────────────
def transform(raw: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Zwei Formen je Kandidat, 1 Tag verzögert, auf Kalendertage gebracht (Wochenenden = letzter Wert)."""
    x = raw.reindex(pd.date_range(min(raw.index.min(), index.min()), index.max(), freq="D"))
    x = x.ffill(limit=5).combine_first(x[[c for c in ("m2us",) if c in x]].ffill(limit=45))   # Monatswerte länger
    x = x.shift(1)
    out = pd.DataFrame(index=x.index)
    for k in raw.columns:
        s = np.log(x[k].where(x[k] > 0)) if k in ("wiki", "stable", "nasdaq", "vix", "m2us", "netliq") else x[k]
        r = s.rolling(365, min_periods=180)
        out[f"{k}_niveau"] = (s - r.mean()) / r.std()
        out[f"{k}_chg30"] = s.diff(30)
        if k in LEAD_KEYS:
            out[f"{k}_lead70"] = s.diff(90).shift(LEAD_DAYS)          # 3-Monats-Wachstum, 70 Tage vorher
    return out.reindex(index)


def targets(close: pd.Series) -> pd.DataFrame:
    lr = np.log(close).diff()
    return pd.DataFrame({
        "f7": close.shift(-8) / close.shift(-1) - 1,
        "f30": close.shift(-31) / close.shift(-1) - 1,
        "risk30": lr[::-1].rolling(30).std()[::-1].shift(-1) * np.sqrt(365),
    })


def _ic(x: pd.Series, y: pd.Series, step: int) -> tuple[float, float, int]:
    s = pd.concat([x, y], axis=1).dropna().iloc[::step]
    if len(s) < 12:
        return np.nan, np.nan, len(s)
    r, p = stats.spearmanr(s.iloc[:, 0], s.iloc[:, 1])
    return float(r), float(p), len(s)


def shift_p(x: pd.Series, y: pd.Series, step: int, n: int = N_SHIFT, seed: int = 0) -> float:
    """Zufalls-Test, der Trends/Autokorrelation erhält: Merkmal kreisförmig um zufällige 90–(N−90) Tage verschieben
    und IC neu rechnen. p = Anteil verschobener |IC| ≥ echter |IC|. Filtert Schein-Zusammenhänge zweier Trends."""
    s = pd.concat([x, y], axis=1).dropna()
    if len(s) < 400:
        return np.nan
    a, b = s.iloc[:, 0].to_numpy(), s.iloc[:, 1].to_numpy()
    real = abs(stats.spearmanr(a[::step], b[::step])[0])
    rng = np.random.default_rng(seed)
    cnt = 0
    for k in rng.integers(90, len(a) - 90, size=n):
        r = abs(stats.spearmanr(np.roll(a, k)[::step], b[::step])[0])
        cnt += r >= real
    return float((cnt + 1) / (n + 1))


def evaluate(feats: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in feats.columns:
        k, form = col.rsplit("_", 1)
        name, why, exp = CANDIDATES[k]
        f = feats[col].dropna()
        if len(f) < 400:
            continue
        mid = f.index[0] + (f.index[-1] - f.index[0]) / 2
        row = {"Kandidat": name, "Form": {"niveau": "Niveau (z 365 T.)", "chg30": "Veränderung 30 T.",
                                           "lead70": f"Wachstum 90 T., {LEAD_DAYS} T. Vorlauf"}[form],
               "von": f.index[0], "Begründung": why, "col": col}
        verdicts = []
        for tname, step in (("f7", 7), ("f30", 30), ("risk30", 30)):
            a = _ic(feats.loc[:mid, col], tg.loc[:mid, tname], step)[0]
            b = _ic(feats.loc[mid:, col], tg.loc[mid:, tname], step)[0]
            allr, p, n = _ic(feats[col], tg[tname], step)
            lab = {"f7": "Rendite 7 T.", "f30": "Rendite 30 T.", "risk30": "Risiko 30 T."}[tname]
            row[f"IC {lab} 1. Hälfte"], row[f"IC {lab} 2. Hälfte"] = a, b
            halves = np.isfinite(a) and np.isfinite(b) and a * b > 0 and min(abs(a), abs(b)) >= MIN_IC
            ps = shift_p(feats[col], tg[tname], step) if halves else np.nan
            row[f"p Zufall {lab}"] = ps
            stable = halves and np.isfinite(ps) and ps < P_MAX
            row[f"{lab}"] = ("✅ stabil" if stable else "🟡 nur Hälften" if halves else
                             "🔄 kippt" if np.isfinite(a) and np.isfinite(b) and a * b < 0
                             and max(abs(a), abs(b)) >= MIN_IC else "– schwach")
            verdicts.append(stable)
        row["Besteht"] = any(verdicts)
        rows.append(row)
    return pd.DataFrame(rows)


def walk_forward_gain(d: pd.DataFrame, feats: pd.DataFrame, cols: list[str], h: int = 30) -> pd.DataFrame:
    """AUC Out-of-Sample: Basismodell (Kurs + Sentiment) vs. Basis + Kandidat."""
    base = ml.SENT + ml.PRICE
    dd = d.join(feats[cols], how="left")
    pr0 = ml.walk_forward(dd, h, base)
    a0 = ml.scores(pr0).get("AUC", np.nan)
    rows = [{"Variante": "Basis (Kurs + Sentiment)", "AUC": a0, "Zugewinn": 0.0}]
    for c in cols:
        a = ml.scores(ml.walk_forward(dd, h, base + [c])).get("AUC", np.nan)
        rows.append({"Variante": f"+ {c}", "AUC": a, "Zugewinn": a - a0})
    if len(cols) > 1:
        a = ml.scores(ml.walk_forward(dd, h, base + cols)).get("AUC", np.nan)
        rows.append({"Variante": "+ alle bestandenen", "AUC": a, "Zugewinn": a - a0})
    return pd.DataFrame(rows)
