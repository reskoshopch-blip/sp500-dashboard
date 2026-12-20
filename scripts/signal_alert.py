"""Signal-Alarm: rechnet die Signal-Zentrale und schickt eine Telegram-Nachricht, wenn ≥ 3 von 7 Modellen bullish sind.

Läuft stündlich über GitHub Actions (.github/workflows/signal_alert.yml). Schlüssel kommen NUR aus Umgebungsvariablen
(GitHub → Settings → Secrets): HYBLOCK_API_KEY, TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID.
  python scripts/signal_alert.py           normaler Lauf
  python scripts/signal_alert.py --test    schickt nur eine Testnachricht
  python scripts/signal_alert.py --dry     rechnet, schickt aber nichts (Ausgabe in der Konsole)
  python scripts/signal_alert.py --full    1 Jahr rechnen (für den Backtest auf der Seite), sonst 120 Tage
Ergebnis landet in out/ und wird vom Workflow in den Branch «data» gelegt → die Seite lädt es sofort.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STATE = Path(os.getenv("ALERT_STATE", ".alert_state/state.json"))
DAYS = 120   # genug Vorlauf für alle Perzentile/Mediane (längstes Fenster: 90 T. im Long-Finder, 30 T. Volatilität)


def send(text: str) -> None:
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN", "").strip(), os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not chat:
        raise SystemExit("TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID fehlen (GitHub → Settings → Secrets).")
    r = httpx.post(f"https://api.telegram.org/bot{tok}/sendMessage", json={"chat_id": chat, "text": text},
                   timeout=20)
    if r.status_code != 200:
        raise SystemExit(f"Telegram-Fehler {r.status_code}: {r.text[:200]}")


def load() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:  # noqa: BLE001
        return {}


def save(s: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s))


def decide(cur: dict, prev: dict, alarm_min: int, key: str = "bull") -> tuple[bool, dict]:
    """Nachricht bei neuer Episode (Schwelle neu erreicht) oder wenn innerhalb der Episode weitere Modelle dazukommen."""
    cur = {**cur, "bull": cur[key]}
    on = cur["bull"] >= alarm_min
    was = bool(prev.get("active"))
    fire = on and (not was or cur["bull"] > int(prev.get("max_bull", 0)))
    new = {"active": on, "max_bull": max(cur["bull"], int(prev.get("max_bull", 0))) if on and was else
           (cur["bull"] if on else 0), "t": str(cur["t"])}
    return fire, new


def main() -> None:
    args = set(sys.argv[1:])
    if "--test" in args:
        send("✅ Signal-Alarm verbunden. Nachrichten bei: ≥ 3 von 7 Modellen bullish, ≥ 3 von 5 bärisch, "
             "sofort bei Top-Signalen (Long-Finder-Kombi, Bids fangen den Fall) und bei jedem Modell-Wechsel.")
        print("Testnachricht gesendet.")
        if "--full" not in args:          # beide Haken an → nach dem Test trotzdem das Jahr rechnen
            return
    from src.crypto import signal_hub as sh
    full = "--full" in args
    d, info = sh.collect(365 if full else DAYS)
    out = Path("out")
    out.mkdir(exist_ok=True)
    broken = [k for k, v in info.items() if "HYBLOCK_API_KEY" in str(v) or "429" in str(v)]
    if broken:                                   # unvollständig → nicht veröffentlichen (Seite rechnet dann live)
        print("Nicht veröffentlicht, unvollständig:", broken)
    else:
        d.to_parquet(out / ("signal_hub_365.parquet" if full else "signal_hub_live.parquet"))
        (out / ("meta_365.json" if full else "meta_live.json")).write_text(json.dumps(
            {"updated": pd.Timestamp.now(tz="UTC").isoformat(), "info": info}, ensure_ascii=False, default=str))
    cur = sh.latest(d)
    print(json.dumps({k: str(v) for k, v in cur.items()}, ensure_ascii=False))
    if info:
        print("Hinweise:", json.dumps(info, ensure_ascii=False)[:1500])
    st = load()
    st_bull = st.get("bull", st if "active" in st else {})     # alter Zustand (nur bullish) bleibt gültig
    msgs = []
    fire, nb = decide(cur, st_bull, sh.ALARM_MIN, "bull")
    if fire:
        msgs.append(sh.message(cur))
    fire, nr = decide(cur, st.get("bear", {}), sh.BEAR_MIN, "bear")
    if fire:
        msgs.append(sh.message_bear(cur))
    prev_top = set(st.get("top", []))
    for c in cur["top"]:
        if c not in prev_top:                                  # Modell neu angeschlagen
            msgs.append(sh.message_top(cur, c))
    states = sh.model_states(d)
    fl = sh.flips(st.get("models", {}), states)
    if fl:
        msgs.append(sh.message_flips(cur, fl))
    for txt in msgs:
        print(txt, "\n---")
        if "--dry" not in args:
            send(txt)
    if "--dry" not in args:
        save({"bull": nb, "bear": nr, "top": cur["top"], "models": states})


if __name__ == "__main__":
    main()
