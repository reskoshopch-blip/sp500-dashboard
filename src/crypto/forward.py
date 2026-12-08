"""Automatischer Forward-Test für eingefrorene Positionierungs-Modelle (Akkumulations-Scalps, Long-Finder-Kombi).

Kein Speicher nötig: die Regeln sind eingefroren (Fingerabdruck), darum ist jedes Signal NACH dem Freeze-Zeitpunkt
echtes Out-of-Sample – es wird bei jedem Laden aus den Hyblock-Daten neu berechnet. Ändert sich der Regel-Code,
meldet der Fingerabdruck das, und der Test ist nicht mehr sauber.
"""
from __future__ import annotations

import hashlib
import inspect

import numpy as np
import pandas as pd

FREEZE = pd.Timestamp("2026-12-08 22:00", tz="UTC")   # Jonas, 08.12.2026: «ML-Tool soll das im Hintergrund testen»


def rule_hash(*objs) -> str:
    h = hashlib.sha1()
    for o in objs:
        h.update((inspect.getsource(o) if callable(o) else repr(o)).encode())
    return h.hexdigest()[:12]


def summary(name: str, tr: pd.DataFrame) -> dict:
    tr = tr if len(tr) else pd.DataFrame(columns=["Signal", "netto"])
    sig = pd.to_datetime(tr["Signal"], utc=True)
    bt, fw = tr[sig < FREEZE], tr[sig >= FREEZE]
    f = lambda x, fn: fn(x["netto"]) if len(x) else np.nan  # noqa: E731
    n = len(fw)
    if n == 0:
        verdict = "⏳ noch keine Trades seit Freeze"
    elif n < 10:
        verdict = "⏳ läuft – noch zu wenig Trades (" + ("bisher positiv" if fw["netto"].mean() > 0 else "bisher negativ") + ")"
    else:
        verdict = "✅ hält im Forward-Test" if fw["netto"].mean() > 0 else "❌ hält im Forward-Test nicht"
    return {"Modell": name,
            "Backtest Trades": len(bt), "Backtest Treffer": f(bt, lambda s: (s > 0).mean()),
            "Backtest Ø netto": f(bt, np.mean),
            "Forward Trades": n, "Forward Treffer": f(fw, lambda s: (s > 0).mean()),
            "Forward Ø netto": f(fw, np.mean),
            "Forward Summe": f(fw, lambda s: float(np.prod(1 + s) - 1)), "Stand": verdict}


def last_signals(tr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    if not len(tr):
        return tr
    return tr[pd.to_datetime(tr["Signal"], utc=True) >= FREEZE].iloc[::-1].head(n)
