"""Ein gemeinsames Replay für alle BTC-Seiten.

Der Zeitpunkt liegt in st.session_state["_grp"] (kein Widget-Schlüssel) und überlebt deshalb den Seitenwechsel:
wer auf «BTC Modell-Konsens» den 29.11. 20:00 einstellt, sieht auf «BTC Multi-Timeframe» denselben Zeitpunkt.
Jede Seite hat eigene Widget-Schlüssel (Präfix), die bei jedem Lauf aus dem gemeinsamen Zustand gefüllt werden.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

_G = "_grp"


def _now_local() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Europe/Zurich").tz_localize(None)


def _state() -> dict:
    if _G not in st.session_state:
        t0 = (_now_local() - pd.Timedelta(days=3)).floor("h")
        st.session_state[_G] = {"on": False, "date": t0.date(), "time": t0.time(), "future": True, "ver": 0}
    return st.session_state[_G]


def _push(pre: str) -> None:
    """Widget → gemeinsamer Zustand (on_change)."""
    g = _state()
    ss = st.session_state
    for k, w in (("on", f"{pre}_replay"), ("date", f"{pre}_rp_date"), ("time", f"{pre}_rp_time"),
                 ("future", f"{pre}_rp_future")):
        if w in ss:
            g[k] = ss[w]
    g["ver"] += 1
    ss[f"{pre}_ver"] = g["ver"]


def _shift(delta: pd.Timedelta, pre: str) -> None:
    g = _state()
    cur = pd.Timestamp.combine(g["date"], g["time"])
    new = min(cur + delta, _now_local())
    g["date"], g["time"] = new.date(), new.time().replace(second=0, microsecond=0)
    g["ver"] += 1
    # Widget-Werte direkt mitziehen (Callback läuft vor dem nächsten Lauf)
    st.session_state[f"{pre}_rp_date"], st.session_state[f"{pre}_rp_time"] = g["date"], g["time"]
    st.session_state[f"{pre}_ver"] = g["ver"]


def global_replay(pre: str, label: str, step: pd.Timedelta = pd.Timedelta(hours=1), step_label: str = "1 Stunde",
                  time_step: int = 3600) -> tuple[bool, pd.Timestamp | None, bool]:
    """Zeichnet Schalter + Steuerung. Gibt (an?, Zeitpunkt in UTC, Zukunft zeigen?) zurück."""
    g = _state()
    ss = st.session_state
    if ss.get(f"{pre}_ver") != g["ver"] or f"{pre}_replay" not in ss:      # andere Seite hat geändert → übernehmen
        ss[f"{pre}_replay"], ss[f"{pre}_rp_date"] = g["on"], g["date"]
        ss[f"{pre}_rp_time"], ss[f"{pre}_rp_future"] = g["time"], g["future"]
        ss[f"{pre}_ver"] = g["ver"]
    on = st.toggle(label, key=f"{pre}_replay", on_change=_push, args=(pre,),
                   help="Gilt für alle BTC-Seiten gleichzeitig – der Zeitpunkt bleibt beim Seitenwechsel erhalten.")
    if not on:
        return False, None, True
    c = st.columns([2, 2, 1, 1, 1, 1])
    c[0].date_input("Datum", key=f"{pre}_rp_date", on_change=_push, args=(pre,),
                    max_value=pd.Timestamp.now(tz="Europe/Zurich").date(),
                    min_value=(pd.Timestamp.now() - pd.Timedelta(days=1000)).date())
    c[1].time_input("Uhrzeit (Zürich)", key=f"{pre}_rp_time", step=time_step, on_change=_push, args=(pre,))
    for col, (lab, dl, hlp, k) in zip(c[2:], (("◀◀", -pd.Timedelta(days=1), "1 Tag zurück", "b1"),
                                              ("◀", -step, f"{step_label} zurück", "b2"),
                                              ("▶", step, f"{step_label} vor", "b3"),
                                              ("▶▶", pd.Timedelta(days=1), "1 Tag vor", "b4"))):
        col.button(lab, key=f"{pre}_{k}", on_click=_shift, args=(dl, pre), help=hlp, width="stretch")
    fut = st.checkbox("Zeigen, was danach passierte", key=f"{pre}_rp_future", on_change=_push, args=(pre,))
    end = pd.Timestamp.combine(ss[f"{pre}_rp_date"], ss[f"{pre}_rp_time"])
    return True, end.tz_localize("Europe/Zurich").tz_convert("UTC"), bool(fut)
