"""BTC ML-Modell: Börsenflüsse + Sentiment/Orderflow + Kurs, ehrlich per Walk-Forward geprüft."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_auc_score

from src.components.ui import plot, theme_mode
from src.config import get_settings
from src.crypto import btc_ml as ml
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
N3 = st.column_config.NumberColumn(format="%.3f")
NAMES = {"netz": "Netto-Fluss z", "res7": "Reserve 7 T.", "res30": "Reserve 30 T.", "res90": "Reserve 90 T.",
         "in_pct": "Zufluss-Perzentil 2 J.", "out_z": "Abfluss z", "fg": "Fear & Greed", "fg_chg7": "F&G Δ 7 T.",
         "fund7": "Funding 7 T.", "cvd_z": "Spot-CVD 14 T. (z)", "ret7": "Kurs 7 T.", "ret30": "Kurs 30 T.",
         "ret90": "Kurs 90 T.", "vol30": "Volatilität 30 T.", "ma200": "Abstand 200-T.-Schnitt",
         "dd365": "Abstand Jahreshoch"}


@st.cache_data(ttl=6 * 3600, max_entries=2, show_spinner=False)
def _data(bucket: int, bt_mtime: float):
    from src.pages.btc_flows import _load
    cm, src, err = _load(bucket)
    if err or cm is None:
        return None, src, err
    bt = pd.read_parquet(get_settings().data_dir / "geo" / "btc_boden_top.parquet").set_index("d")
    d = ml.features(cm, bt)
    last = d["netz"].last_valid_index()
    return d.loc[:last], src, None


@st.cache_data(ttl=6 * 3600, max_entries=8, show_spinner=False)
def _run(d: pd.DataFrame, h: int, kind: str):
    pr = ml.walk_forward(d, h, kind=kind)
    nf = ml.walk_forward(d, h, ml.SENT + ml.PRICE, kind)
    fo = ml.walk_forward(d, h, ml.FLOW, kind)
    imp = ml.importance(d, pr, h, kind)
    p_now, t_now = ml.latest(d, h, kind)
    return pr, nf, fo, imp, p_now, t_now


def page() -> None:
    st.title("BTC ML-Modell")
    st.caption("Sagt voraus, ob BTC in 7 bzw. 30 Tagen höher steht. Merkmale: Börsenflüsse (Coin Metrics), Fear & "
               "Greed, Funding, Spot-CVD und Kurs. Geprüft per Walk-Forward: das Modell lernt immer nur aus der "
               "Vergangenheit und wird alle 90 Tage neu trainiert.")
    p = get_settings().data_dir / "geo" / "btc_boden_top.parquet"
    if not p.exists():
        st.info("Boden-&-Top-Tabelle fehlt (auf dem PC `btc_boden.bat` laufen lassen).")
        return
    with st.spinner("Lade Daten …"):
        d, src, err = _data(int(time.time() // (6 * 3600)), p.stat().st_mtime)
    if err or d is None:
        st.error(f"Daten nicht abrufbar: {err}")
        return
    c = st.columns(2)
    h = c[0].radio("Horizont", [7, 30], index=1, horizontal=True, format_func=lambda x: f"{x} Tage", key="ml_h")
    kind = c[1].radio("Modell", ["logit", "gb"], horizontal=True, key="ml_kind",
                      format_func=lambda x: {"logit": "Logistische Regression", "gb": "Gradient Boosting"}[x])
    with st.spinner("Walk-Forward läuft …"):
        pr, nf, fo, imp, p_now, t_now = _run(d, h, kind)
    sc = ml.scores(pr)
    auc = sc.get("AUC", np.nan)
    st.caption(f"Daten bis {t_now:%d.%m.%Y} · Quelle Flüsse: {src} · Test (nie im Training): "
               f"{pr.index.min():%d.%m.%Y} – {pr.index.max():%d.%m.%Y}, {sc.get('Tage', 0)} Tage")

    usable = np.isfinite(auc) and auc >= 0.55
    if usable:
        (st.success if p_now >= 0.55 else st.error if p_now <= 0.45 else st.info)(
            f"**Heute: {p_now:.0%} Wahrscheinlichkeit, dass BTC in {h} Tagen höher steht** (AUC im Test {auc:.2f})")
    else:
        st.error(f"**Modell NICHT verwendbar – AUC im Test {auc:.2f}** (0,50 = Münzwurf, brauchbar erst ab ~0,55). "
                 f"Die heutige Zahl ({p_now:.0%} «höher in {h} Tagen») ist deshalb wertlos und wird nur zur "
                 "Transparenz gezeigt.")

    st.markdown("##### 1 · Treffsicherheit im Test (Out-of-Sample)")
    rows = [{"Variante": "Alle Merkmale", **ml.scores(pr)},
            {"Variante": "ohne Börsenflüsse", **ml.scores(nf)},
            {"Variante": "nur Börsenflüsse", **ml.scores(fo)}]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", key="ml_sc",
                 column_config={"AUC": N3, "Trefferquote": PCT, "Basisrate (immer «höher»)": PCT, "Brier": N3,
                                "Brier Basis": N3})
    st.caption("AUC: 0,50 = Zufall, unter 0,50 = schlechter als Zufall. Brier: kleiner ist besser, muss unter «Brier "
               "Basis» liegen. Trefferquote muss über der Basisrate liegen, sonst wäre «immer höher» besser.")

    st.markdown("##### 2 · Je Jahr")
    by = pr.groupby(pr.index.year).apply(lambda g: pd.Series(ml.scores(g))).reset_index(names="Jahr")
    st.dataframe(by, hide_index=True, width="stretch", key="ml_year",
                 column_config={"AUC": N3, "Trefferquote": PCT, "Basisrate (immer «höher»)": PCT, "Brier": N3,
                                "Brier Basis": N3})

    st.markdown("##### 3 · Als Strategie (Long ab 55 %, sonst flat, 0,1 % Kosten je Wechsel)")
    eq = ml.strategy(d, pr)
    st.dataframe(pd.DataFrame([{"Strategie": k, **ml.perf(eq[k])} for k in eq.columns if k != "pos"]),
                 hide_index=True, width="stretch", key="ml_perf",
                 column_config={"Rendite total": PCT, "Rendite p.a.": PCT, "Max. Drawdown": PCT,
                                "Sharpe": st.column_config.NumberColumn(format="%.2f")})
    fig = go.Figure()
    for k in eq.columns:
        if k != "pos":
            fig.add_trace(go.Scatter(x=eq.index, y=(eq[k] - 1) * 100, name=k, mode="lines"))
    fig.add_hline(y=0, line=dict(color="#888", dash="dot"))
    base_layout(fig, theme_mode(), "Equity im Testzeitraum (%)", height=380)
    plot(fig, key="ml_eq")

    st.markdown("##### 4 · Welche Merkmale bringen etwas?")
    imp = imp.copy()
    st.dataframe(imp, hide_index=True, width="stretch", key="ml_imp",
                 column_config={k: N3 for k in ("AUC ohne", "AUC mit allen", "Beitrag (AUC)")})
    st.caption("Beitrag > 0: das Modell wird mit der Gruppe besser. Beitrag < 0: ohne die Gruppe wäre es besser.")
    st.markdown("**Einzelne Merkmale: gilt der Zusammenhang aus dem Training auch danach?**")
    st.dataframe(stability(d, h), hide_index=True, width="stretch", key="ml_stab",
                 column_config={"AUC 2019–21": N3, "AUC danach": N3})
    st.caption("AUC je Merkmal allein. Über 0,50 = hoher Wert → eher höher; unter 0,50 = hoher Wert → eher tiefer. "
               "Kippt ein Merkmal von einer Seite auf die andere, lernt das Modell im Training etwas, das danach "
               "falsch ist – genau das macht es schlechter als Zufall.")
    st.caption("Ich bin kein Finanzberater – das ist eine statistische Prüfung, keine Empfehlung.")


def stability(d: pd.DataFrame, h: int) -> pd.DataFrame:
    y = ml.target(d, h)
    rows = []
    for f in ml.FLOW + ml.SENT + ml.PRICE:
        a = []
        for ix in (d.loc["2019-10":"2021-09"].index, d.loc["2021-10":].index):
            s = pd.concat([d.loc[ix, f], y.loc[ix]], axis=1).dropna()
            a.append(roc_auc_score(s.iloc[:, 1], s.iloc[:, 0]) if len(s) > 50 and s.iloc[:, 1].nunique() == 2
                     else np.nan)
        stable = (a[0] - .5) * (a[1] - .5) > 0 and abs(a[1] - .5) >= .03
        flip = (a[0] - .5) * (a[1] - .5) < 0 and abs(a[0] - .5) >= .03
        rows.append({"Merkmal": NAMES.get(f, f), "Gruppe": next(g for g, cs in ml.GROUPS.items() if f in cs),
                     "AUC 2019–21": a[0], "AUC danach": a[1],
                     "Urteil": "✅ stabil" if stable else ("🔄 kippt" if flip else "– kaum Wirkung")})
    return pd.DataFrame(rows)
