"""🔬 Audit-Reiter auf «BTC Modell-Konsens»: Bericht A–G nach dem Alien-Wolf-Audit-System, mit Tabellen und Zahlen."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.components.ui import plot as _ui_plot
from src.components.ui import theme_mode
from src.crypto import audit as au
from src.crypto import audit_data as ad
from src.crypto import konsens as ks
from src.visualization.charts import base_layout

PCT = st.column_config.NumberColumn(format="percent")
NUM2 = st.column_config.NumberColumn(format="%.2f")
P3 = st.column_config.NumberColumn(format="%.3f")
PCT_COLS = ("Trefferquote", "KI 95 % von", "KI 95 % bis", "Ø netto", "Median", "Max. Drawdown", "Summe netto",
            "Ø Zufall", "Train Summe", "Test Trefferquote", "Test Ø netto", "Δ Ø netto", "Abschnitt 3 Ø",
            "Datenabdeckung", "Ø brutto", "Kosten je Trade", "netto ×2 Kosten", "netto ohne Kosten")
VERDICT_BOX = {1: st.warning, 2: st.error, 3: st.error, 4: st.info, 5: st.success}
NAMES = {"kapitulation_1h": "Kapitulation", "orderbuch_1h": "Orderbuch 0–2 %", "cvd_div_1h": "CVD-Divergenz",
         "liqlevels_1h": "Liq-Levels", "umr_1h": "Momentum-Regime", "cvdrsi_1h": "CVD-RSI",
         "bodentop_1h": "Boden & Top", "liqheat_1h": "Heatmap", "flush_1h": "Flush", "p2p_4h": "P2P-Prämie",
         "funding_4h": "Funding", "liqcount_4h": "Liq-Anzahl kum.", "ob510_4h": "Orderbuch 5–10 %"}


def _table(df: pd.DataFrame, key: str) -> None:
    cfg = {c: PCT for c in df.columns if c in PCT_COLS}
    cfg |= {c: P3 for c in df.columns if c.startswith("p ")}
    cfg |= {c: NUM2 for c in df.columns if c in ("Profit Factor", "Sharpe", "Sortino")}
    st.dataframe(df, hide_index=True, width="stretch", key=key, column_config=cfg)


def audit_tab() -> None:
    st.subheader("🔬 Modell-Audit")
    st.caption("Streng statt wohlwollend: Einstieg erst zur nächsten Kerze, feste Haltedauer, eine Position gleichzeitig, "
               "Kosten abgezogen, Vergleich gegen Zufall. Ziel: herausfinden, ob es eine echte Edge gibt – "
               "nicht, die Modelle gut aussehen zu lassen.")
    store = st.session_state.get("_ks_audit", {})
    what = st.radio("Was prüfen?", ["1h Konsens", "4h Konsens", "Safe Trades"], horizontal=True, key="au_what")
    with st.expander("Kosten-Annahmen"):
        c = st.columns(3)
        fee = c[0].number_input("Gebühr je Seite %", 0.0, 0.5, au.FEE * 100, 0.01, key="au_fee") / 100
        slip = c[1].number_input("Slippage je Seite %", 0.0, 0.5, au.SLIP * 100, 0.01, key="au_slip") / 100
        fund = c[2].number_input("Funding je 8 Std. %", 0.0, 0.2, au.FUND_8H * 100, 0.005, key="au_fund",
                                 format="%.3f") / 100
    kw = dict(fee=fee, slip=slip, fund8h=fund)
    long = st.toggle("📅 Auf die letzten 2 Jahre testen (erstes Laden dauert 1–3 Min., danach 12 Std. im Speicher)",
                     value=True, key="au_long")
    if long:
        store = _long_store(what)
        if store is None:
            return
    if what == "Safe Trades":
        d = store.get("safe")
        if d is None or d.empty:
            st.info("Safe-Trades-Daten fehlen (Hyblock-Schlüssel / Kurse nicht geladen).")
            return
        _audit_safe(d, kw)
    else:
        tf = what.split()[0]
        ctx = store.get(tf)
        if not ctx or not ctx.get("series"):
            st.info(f"Keine {tf}-Modelldaten geladen.")
            return
        _audit_konsens(tf, ctx, kw)


@st.cache_data(ttl=12 * 3600, max_entries=2, show_spinner=False)
def _long_1h(day: int, bt_mtime: float):
    from src.pages.btc_konsens import _boden_table
    try:
        return ad.build_1h(730, None, _boden_table(bt_mtime) if bt_mtime else None), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)[:300]


@st.cache_data(ttl=12 * 3600, max_entries=2, show_spinner=False)
def _long_4h(day: int):
    try:
        return ad.build_4h(730), None
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)[:300]


def _long_store(what: str) -> dict | None:
    """2-Jahres-Daten laden (gecacht) und im Format der Reiter zurückgeben. Replay: nur bis zum Zeitpunkt."""
    from src.config import get_settings
    import time
    day = int(time.time() // 86400)
    with st.spinner("Lade 2 Jahre Kurse und Hyblock-Daten und rechne alle Modelle neu … (nur beim ersten Mal)"):
        if what == "4h Konsens":
            res, err = _long_4h(day)
        else:
            bp = get_settings().data_dir / "geo" / "btc_boden_top.parquet"
            res, err = _long_1h(day, bp.stat().st_mtime if bp.exists() else 0.0)
    if err or res is None:
        st.error(f"2-Jahres-Daten nicht abrufbar: {err}")
        return None
    g = st.session_state.get("_ks_rp", {})
    if g.get("replay"):
        res = ad.cut(res, g.get("cut"))
        st.caption("⏪ Replay aktiv: geprüft wird nur bis zum eingestellten Zeitpunkt.")
    if res.get("errors"):
        st.warning("Nicht alles ladbar: " + " · ".join(f"{k}: {v}" for k, v in res["errors"].items()))
    with st.expander("Welche Daten sind drin? (pro Modell)"):
        cov = ad.coverage(res)
        if len(cov):
            cov["Modell"] = cov["Modell"].map(lambda k: NAMES.get(k, k))
        st.dataframe(cov, hide_index=True, width="stretch", key=f"au_cov_{what}")
        st.caption("Der Konsens zählt nur dort, wo ALLE Modelle Daten haben – das Modell mit der kürzesten Historie "
                   "bestimmt den Zeitraum.")
    tf = "4h" if what == "4h Konsens" else "1h"
    return {tf: {"series": res["series"], "liq_green": bool(st.session_state.get("ks_liq_green", False))},
            "safe": res.get("safe")}


def _status_rules() -> None:
    h = au.rules_hash()
    frz = au.FREEZE_UTC.tz_convert("Europe/Zurich")
    if h == au.FREEZE_HASH:
        st.caption(f"🧊 Regeln eingefroren seit {frz:%d.%m.%Y %H:%M} (Fingerabdruck {h}). Alles danach ist echter "
                   "Out-of-Sample-Test – bitte an den Regeln nichts mehr drehen.")
    else:
        st.warning(f"⚠️ Regeln wurden seit dem Freeze ({frz:%d.%m.%Y}) geändert (Fingerabdruck {h} ≠ "
                   f"{au.FREEZE_HASH}). Der Forward-Test ist nicht mehr sauber → Freeze neu setzen.")


def _basis(px: pd.DataFrame, label: str) -> float:
    days = (px.index[-1] - px.index[0]) / pd.Timedelta(days=1)
    z = lambda t: t.tz_convert("Europe/Zurich").strftime("%d.%m.%Y")  # noqa: E731
    st.caption(f"Datenbasis {label}: {z(px.index[0])} – {z(px.index[-1])} · {len(px)} Kerzen ≈ {days:.0f} Tage "
               "(so viel, wie die Reiter geladen haben).")
    return days


def _equity(trs: dict[str, pd.DataFrame], title: str, key: str) -> None:
    fig = go.Figure()
    for nm, tr in trs.items():
        if len(tr):
            fig.add_trace(go.Scatter(x=tr["Ausstieg"], y=(np.cumprod(1 + tr["netto"].to_numpy()) - 1) * 100,
                                     mode="lines+markers", name=nm))
    fig.add_hline(y=0, line=dict(color="#888", dash="dot"))
    base_layout(fig, theme_mode(), title, height=360)
    fig.update_layout(dragmode=False, yaxis_title="% netto (aufgezinst)")
    _ui_plot(fig, key=key)


def _cost_table(rows_tr: dict[str, pd.DataFrame], hold: int, bh: float, kw: dict) -> pd.DataFrame:
    k = au.cost(hold, bh, **kw)
    out = []
    for nm, tr in rows_tr.items():
        if not len(tr):
            continue
        g = tr["brutto"]
        out.append({"Strategie": nm, "Trades": len(tr), "Ø brutto": g.mean(), "Kosten je Trade": k,
                    "Ø netto": g.mean() - k, "netto ×2 Kosten": g.mean() - 2 * k, "netto ohne Kosten": g.mean()})
    return pd.DataFrame(out)


def _audit_konsens(tf: str, ctx: dict, kw: dict) -> None:
    active = {m.key for m in ks.models_for(tf)}
    series = {k: v for k, v in ctx["series"].items() if k in active and v is not None and len(v)}
    filt = tf == "1h" and bool(st.session_state.get("ks_long_filter", True))
    thr = ks.THRESHOLD_4H if tf == "4h" else ks.THRESHOLD
    lt = ks.LONG_THRESHOLD_1H if filt else None
    kd = ks.konsens_score(series, ctx.get("liq_green", False), threshold=thr, long_threshold=lt, confirm_long=filt)
    if kd.empty or "close" not in kd or len(kd) < 50:
        st.info("Zu wenig gemeinsame Daten für den Konsens.")
        return
    px = kd[[c for c in ("open", "high", "low", "close") if c in kd]]
    bh = au.bar_hours(px.index)
    default_h = 24 if tf == "1h" else 18
    hold = st.select_slider("Haltedauer je Trade (Kerzen)", [4, 6, 12, 18, 24, 42, 72], value=default_h,
                            key=f"au_hold_{tf}", help=f"1 Kerze = {bh:g} Std.")
    _status_rules()
    days = _basis(px, f"{tf}-Konsens (Zeitraum, in dem alle Modelle Daten haben)")
    days_after = max((px.index[-1] - au.FREEZE_UTC) / pd.Timedelta(days=1), 0)

    # ── Strategien: Konsens + jedes Modell einzeln ──
    res, trs = [], {}
    for side, col in (("Long", "kons_long"), ("Short", "kons_short")):
        r, tr = au.evaluate(f"Konsens {side}", kd[col], px, side, hold, **kw)
        res.append(r)
        trs[f"Konsens {side}"] = tr
    feat = []
    for k, f in series.items():
        wl, ws, _ = ks.WEIGHTS[k]
        m = next((x for x in ks.MODELS if x.key == k), None)
        cover = float(f.reindex(px.index)["close"].notna().mean()) if "close" in f else np.nan
        for side, w, col in (("Long", wl, "sig_long"), ("Short", ws, "sig_short")):
            if w <= 0 or col not in f:
                continue
            r, tr = au.evaluate(NAMES.get(k, k), f[col].reindex(px.index), px, side, hold, **kw)
            seg = au.segments(tr, px.index, days)
            last = seg.iloc[-1]["Ø netto"]
            feat.append({"Modell": NAMES.get(k, k), "Richtung": side,
                         "Hypothese": (m.rule[:110] + "…") if m and len(m.rule) > 110 else (m.rule if m else ""),
                         "Trades": r["Trades"], "Trefferquote": r.get("Trefferquote"), "Ø netto": r.get("Ø netto"),
                         "p vs. Zufall": r.get("p vs. Zufall"), "Abschnitt 3 Ø": last, "Datenabdeckung": cover,
                         "Empfehlung": au.recommend(r, last)})

    # Walk-Forward je Richtung
    grid = (1, 2, 3) if tf == "4h" else (2, 3, 4, 5)
    tr_d, te_d = (180, 30) if days > 300 else ((21, 7) if tf == "1h" else (60, 20))
    wf = {}
    for side in ("Long", "Short"):
        dflt = (lt or thr) if side == "Long" else thr
        rounds, oos = au.walk_forward(kd, side, grid, dflt, hold, tr_d, te_d, confirm=filt and side == "Long", **kw)
        wf[side] = (rounds, oos, au.metrics(oos, days) if len(rounds) else None)

    # ── A. Executive Summary ──
    st.markdown("### A · Executive Summary")
    cols = st.columns(2)
    for c, side, r in zip(cols, ("Long", "Short"), res):
        fw = au.forward(trs[f"Konsens {side}"], days_after)
        code, lab, why = au.verdict(r, wf[side][2], fw, r.get("p vs. Zufall", np.nan))
        with c:
            VERDICT_BOX[code](f"**Konsens {side}: {code} · {lab}**")
            st.markdown("\n".join(f"- {w}" for w in why))
    good = [x for x in feat if x["Empfehlung"].startswith("Behalten")]
    nada = [x for x in feat if x["Empfehlung"] == "Kein Mehrwert nach Kosten"]
    st.markdown(f"**Wichtigste Erkenntnisse:** {len(feat)} Einzelsignale geprüft · {len(good)} mit messbarem "
                f"Vorteil (≥ {au.MIN_TRADES} Trades, p < 0,05, auch im neuesten Abschnitt positiv) · {len(nada)} nach "
                "Kosten negativ.  \n**Grösste Risiken:** kurze Datenbasis, Regeln wurden auf denselben Daten "
                "eingestellt (In-Sample), Kosten fressen kurze Trades.")

    # ── B. Feature Analysis ──
    st.markdown("### B · Feature-Analyse (jedes Modell allein gehandelt)")
    st.caption(f"Jedes Modell als eigene Strategie: gleiche Haltedauer ({hold} Kerzen), gleiche Kosten. «p vs. Zufall» "
               "= wie oft zufällige Einstiege gleich gut oder besser waren (unter 0,05 = auffällig). «Abschnitt 3» = "
               "neueste 20 % der Daten.")
    _table(pd.DataFrame(feat), f"au_feat_{tf}")

    # ── C. Statistical Performance ──
    st.markdown("### C · Statistische Performance (Konsens)")
    _table(pd.DataFrame(res), f"au_perf_{tf}")
    st.caption("KI 95 % = Wilson-Konfidenzintervall der Trefferquote · Sharpe/Sortino auf Trade-Basis hochgerechnet "
               "aufs Jahr · p (t-Test) = Ø netto ≠ 0 · Trades überlappen nicht.")
    st.markdown("**Benchmarks**")
    _table(au.benchmarks(px, hold, **kw), f"au_bench_{tf}")
    _equity(trs, f"Konsens {tf} – Equity der Trades (netto)", f"au_eq_{tf}")

    # ── D. Model Validation ──
    st.markdown("### D · Validierung")
    for side in ("Long", "Short"):
        st.markdown(f"**Chronologischer Split – Konsens {side}**")
        _table(au.segments(trs[f"Konsens {side}"], px.index, days), f"au_seg_{tf}_{side}")
    st.caption("⚠️ Die Regeln wurden auf diesen Daten eingestellt → alle drei Abschnitte sind In-Sample. Der Split zeigt "
               "nur, ob es über die Zeit stabil ist, nicht ob es auf neuen Daten funktioniert.")
    for side in ("Long", "Short"):
        rounds, oos, m = wf[side]
        st.markdown(f"**Walk-Forward – Konsens {side}** (Schwelle aus {grid} je Runde nur aus den letzten {tr_d} Tagen "
                    f"gewählt, dann {te_d} Tage gehandelt)")
        if rounds.empty:
            st.caption("Zu wenig Daten für mindestens eine Runde.")
            continue
        _table(rounds, f"au_wf_{tf}_{side}")
        if m:
            st.caption(f"Alle Testfenster zusammen (Out-of-Sample): {m['Trades']} Trades"
                       + (f" · Trefferquote {m['Trefferquote']:.0%} · Ø netto {m['Ø netto']:+.2%}"
                          if m["Trades"] else ""))
    frz = au.FREEZE_UTC.tz_convert("Europe/Zurich").strftime("%d.%m.%Y %H:%M")
    st.markdown("**Holdout:** verbraucht – die Daten der letzten 2 Jahre wurden bereits zum Einstellen angeschaut.  \n"
                f"**Forward-Test (neuer Holdout):** alle Signale ab {frz}.")
    fw_rows = [{"Strategie": nm, **au.forward(tr, days_after)} for nm, tr in trs.items()]
    _table(pd.DataFrame(fw_rows), f"au_fw_{tf}")

    # ── E. Risk ──
    st.markdown("### E · Risiko")
    reg = pd.concat([au.regimes(trs["Konsens Long"], px), au.regimes(trs["Konsens Short"], px)], ignore_index=True)
    if len(reg):
        reg = reg.groupby(["Gruppe", "Phase"], as_index=False).apply(
            lambda g: pd.Series({"Trades": int(g["Trades"].sum()),
                                 "Trefferquote": np.average(g["Trefferquote"], weights=g["Trades"]),
                                 "Ø netto": np.average(g["Ø netto"], weights=g["Trades"])}), include_groups=False)
        reg["Trades"] = reg["Trades"].astype(int)
        st.markdown("**Nach Marktphase** (beide Richtungen zusammen)")
        _table(reg, f"au_reg_{tf}")
    st.markdown("**Transaktionskosten** – wie viel bleibt bei doppelten Kosten?")
    _table(_cost_table(trs, hold, bh, kw), f"au_cost_{tf}")
    st.caption("Drawdown und längste Verlustserie stehen in Tabelle C.")

    # ── Ablation (Teil von B/F) ──
    st.markdown("### Ablation – braucht es jedes Modell?")
    for side in ("Long", "Short"):
        ab = au.ablation(series, ctx.get("liq_green", False), side, thr, hold, lt, filt, **kw)
        if len(ab):
            ab["Variante"] = ab["Variante"].map(lambda v: next((f"ohne {n}" for k, n in NAMES.items()
                                                                 if v == f"ohne {k}"), v))
            st.markdown(f"**Konsens {side}**")
            _table(ab, f"au_abl_{tf}_{side}")
    st.caption("Δ Ø netto > 0 heisst: OHNE dieses Modell wäre es besser gewesen. Bei so wenigen Trades ist das Rauschen "
               "– nicht automatisch löschen, erst im Forward-Test bestätigen.")
    _errors_and_next(tf, days, sum(r["Trades"] for r in res))


def _audit_safe(d: pd.DataFrame, kw: dict) -> None:
    px = d[["open", "high", "low", "close"]]
    _status_rules()
    days = _basis(px, "Safe Trades (1h)")
    days_after = max((px.index[-1] - au.FREEZE_UTC) / pd.Timedelta(days=1), 0)
    res, trs = [], {}
    for key, side, name, _rule, _test, hold in ks.SAFE:
        if key in ("safe_boden", "safe_top"):
            continue                                   # Zonen über Wochen, kein Einstiegssignal
        r, tr = au.evaluate(name, d[key], px, side, hold, **kw)
        r["Haltedauer"] = hold
        res.append(r)
        trs[name] = tr
    for side, hold in (("Long", 24), ("Short", 24)):
        keys = [k for k, s, *_ in ks.SAFE if s == side and k not in ("safe_boden", "safe_top")]
        r, tr = au.evaluate(f"Alle Safe {side} (24 Std.)", d[keys].any(axis=1), px, side, hold, **kw)
        r["Haltedauer"] = hold
        res.append(r)
        trs[f"Alle Safe {side}"] = tr

    st.markdown("### A · Executive Summary")
    for r in res[-2:]:
        nm = r["Strategie"]
        tr = trs[nm.split(" (")[0]]
        code, lab, why = au.verdict(r, None, au.forward(tr, days_after), r.get("p vs. Zufall", np.nan))
        VERDICT_BOX[code](f"**{nm}: {code} · {lab}**")
        st.markdown("\n".join(f"- {w}" for w in why))
    st.markdown("**Grösstes Risiko:** Die Kombinationen wurden als die besten aus vielen getesteten ausgewählt "
                "(Auswahl-Effekt). Die hohen Trefferquoten aus dem Hyblock-Test sind deshalb zu optimistisch.")

    st.markdown("### C · Statistische Performance je Signal")
    _table(pd.DataFrame(res), "au_safe_perf")
    st.markdown("**Benchmarks (24 Std.)**")
    _table(au.benchmarks(px, 24, **kw), "au_safe_bench")
    _equity({k: v for k, v in trs.items() if k.startswith("Alle")}, "Safe Trades – Equity (netto)", "au_safe_eq")

    st.markdown("### D · Validierung")
    for nm in ("Alle Safe Long", "Alle Safe Short"):
        st.markdown(f"**Chronologischer Split – {nm}**")
        _table(au.segments(trs[nm], px.index, days), f"au_safe_seg_{nm}")
    st.caption("Walk-Forward entfällt: Safe Trades haben keine Schwelle, die man pro Runde neu wählen könnte. Die Regeln "
               "selbst wurden aber auf den Hyblock-Daten gesucht → alles vor dem Freeze ist In-Sample.")
    st.markdown("**Forward-Test seit Freeze**")
    _table(pd.DataFrame([{"Strategie": nm, **au.forward(tr, days_after)} for nm, tr in trs.items()]), "au_safe_fw")

    st.markdown("### E · Risiko")
    reg = pd.concat([au.regimes(trs["Alle Safe Long"], px), au.regimes(trs["Alle Safe Short"], px)],
                    ignore_index=True)
    if len(reg):
        _table(reg, "au_safe_reg")
    _table(_cost_table({k: v for k, v in trs.items() if k.startswith("Alle")}, 24, 1.0, kw), "au_safe_cost")
    _errors_and_next("Safe", days, sum(r["Trades"] for r in res[-2:]))


def _errors_and_next(tf: str, days: float, n: int) -> None:
    st.markdown("### F · Fehleranalyse")
    rows = [
        ("Look-ahead Bias", "Geprüft", "Einstieg zur nächsten Kerze; Boden & Top nimmt den Vortag; Tagesansicht nur "
         "abgeschlossene Tage; Perzentile rollend (nur Vergangenheit)."),
        ("Look-ahead Bias", "⚠️ Gefunden", "Liq-Anzahl kumulativ (4h) ist an zwei Ablesungen geeicht, eine davon vom "
         "21.11.2026 → der Pegel vor diesem Datum enthält Zukunftswissen. Schwellen ±110/−56 dadurch In-Sample."),
        ("Data Leakage", "⚠️ Gefunden", "Schwellen (z. B. Funding −0,005) wurden nachträglich so gesetzt, dass sie an "
         "bekannten Stellen anschlagen."),
        ("Overfitting", "⚠️ Risiko hoch", "Viele Modelle × viele Schwellen × Safe-Kombinationen auf denselben 2 Jahren "
         "gesucht (Mehrfachtest). Erwartung: live schwächer als im Test."),
        ("Zu geringe Stichprobe", "⚠️" if n < au.MIN_TRADES else "OK",
         f"{n} Konsens-/Gesamt-Trades in {days:.0f} Tagen (Ziel ≥ {au.MIN_TRADES} unabhängige)."),
        ("Datenprobleme", "⚠️", "Hyblock-Werte können nachträglich korrigiert werden; ohne 2-Jahres-Schalter nur ~62 Tage (1h) "
         "bzw. ~250 Tage (4h); kürzeste Modell-Historie begrenzt den Konsens; Modell 9 hängt von einem unsicheren Endpunkt-Namen ab."),
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Prüfung", "Status", "Detail"]), hide_index=True, width="stretch",
                 key=f"au_err_{tf}")
    st.markdown("### G · Verbesserungen (nach Nutzen × Machbarkeit)")
    st.markdown(
        "1. **Forward-Test laufen lassen, Regeln nicht anfassen** – einzige saubere Out-of-Sample-Quelle. Ab 30 Trades "
        "pro Richtung aussagekräftig.\n"
        "2. **Mehr unabhängige Märkte**: dieselben Regeln auf ETH/SOL prüfen – funktioniert eine Edge nur auf BTC, ist "
        "sie eher Zufall.\n"
        "3. **Signale dauerhaft speichern** (z. B. Supabase), damit der Forward-Test nicht aus dem Ladefenster fällt.\n"
        "4. **Modelle ohne Mehrwert aus dem Konsens nehmen** – aber erst, wenn Ablation UND Forward-Test es bestätigen.\n"
        "5. **Einfachere Variante als Gegner**: z. B. nur CVD-Divergenz allein gegen den ganzen Konsens – gewinnt das "
        "einfachere Modell, ist der Rest Komplexität ohne Nutzen.")
    st.caption("Ich bin kein Finanzberater – das ist eine statistische Prüfung, keine Empfehlung.")
