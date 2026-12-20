import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.crypto import signal_hub as sh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import signal_alert as sa  # noqa: E402


def _hub(n=24 * 200, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-05-01", periods=n, freq="h", tz="UTC")
    c = 60000 * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    o = np.r_[c[0], c[:-1]]
    d = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c},
                     index=idx)
    for k in sh.VOTES:
        d[f"v_{k}"] = rng.random(n) < 0.15
    for k in sh.BEAR:
        d[f"b_{k}"] = rng.random(n) < 0.12
    return sh.score(d)


def test_hourly_no_lookahead():
    grid = pd.date_range("2026-12-01", periods=48, freq="h", tz="UTC")
    s4 = pd.Series(False, index=pd.date_range("2026-12-01", periods=12, freq="4h", tz="UTC"))
    s4.iloc[2] = True                                    # 4h-Kerze 08:00–12:00
    h = sh._hourly(s4, grid, pd.Timedelta(hours=4))
    assert not h.loc["2026-12-01 10:00"] and h.loc["2026-12-01 11:00"] and not h.loc["2026-12-01 15:00"]
    q = pd.Series(False, index=pd.date_range("2026-12-01", periods=192, freq="15min", tz="UTC"))
    q.iloc[41] = True                                    # 10:15
    hq = sh._hourly(q, grid, pd.Timedelta(minutes=15), 4)
    assert not hq.loc["2026-12-01 09:00"] and hq.loc["2026-12-01 10:00"] and hq.loc["2026-12-01 13:00"]
    assert not hq.loc["2026-12-01 15:00"]


def test_score_stats():
    d = _hub()
    assert (d["bull"] == d[[f"v_{k}" for k in sh.VOTES]].sum(axis=1)).all()
    assert (d["alarm"] == (d["bull"] >= sh.ALARM_MIN)).all()
    t = sh.stats(d)
    assert len(t) == 6 * len(sh.HOLDS) and t["Regel"].str.contains("Alarm").sum() == 2 * len(sh.HOLDS)
    assert set(t["Richtung"]) == {"Long", "Short"}
    assert len(sh.vote_stats(d)) == len(sh.VOTES) + len(sh.BEAR)
    s = sh.latest(d)
    assert "von 7 Modellen" in sh.message(s) and "von 5 Modellen" in sh.message_bear(s)
    assert "Top-Signal" in sh.message_top(s, "v_lf")
    assert (d["alarm_bear"] == (d["bear"] >= sh.BEAR_MIN)).all()


def test_decide():
    t = pd.Timestamp("2026-12-08", tz="UTC")
    f, s = sa.decide({"bull": 3, "t": t}, {}, 3)
    assert f and s["active"] and s["max_bull"] == 3
    f, s = sa.decide({"bull": 3, "t": t}, s, 3)
    assert not f                                         # gleiche Episode, nichts Neues
    f, s = sa.decide({"bull": 4, "t": t}, s, 3)
    assert f and s["max_bull"] == 4                      # weiteres Modell dazugekommen
    f, s = sa.decide({"bull": 1, "t": t}, s, 3)
    assert not f and not s["active"]
    f, s = sa.decide({"bull": 3, "t": t}, s, 3)
    assert f                                             # neue Episode


def test_collect_wiring(monkeypatch):
    """collect() mit Ersatzdaten: prüft Spalten, Zeitachsen und dass jede Stimme ankommt (ohne Netz)."""
    from src.crypto import accum_scalp as az
    from src.crypto import audit_data as ad
    from src.crypto import long_finder as lf
    from src.crypto import market_phase as mp
    from tests.test_accum_scalp import _df as m15

    rng = np.random.default_rng(1)
    end = pd.Timestamp.now(tz="UTC").floor("h")              # letzte Kerze = gerade laufende Stunde

    def ohlc(freq, n):
        idx = pd.date_range(end=end, periods=n, freq=freq)
        c = 60000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
        o = np.r_[c[0], c[:-1]]
        return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c}, index=idx)

    px1 = ohlc("h", 24 * 60)

    def frame(px, p):
        return px.assign(sig_long=rng.random(len(px)) < p, sig_short=rng.random(len(px)) < p / 2)
    monkeypatch.setattr(ad, "build_1h", lambda days, key, bt=None: {
        "series": {"cvd_div_1h": frame(px1, 0.05), "kapitulation_1h": frame(px1, 0.05),
                   "umr_1h": frame(px1, 0.05)}, "errors": {}, "px": px1})
    px4 = ohlc("4h", 6 * 60)
    monkeypatch.setattr(ad, "build_4h", lambda days, key: {
        "series": {"funding_4h": frame(px4, 0.2), "liqcount_4h": frame(px4, 0.2)}, "errors": {}, "px": px4})
    monkeypatch.setattr(lf, "fetch", lambda days, key=None: (ohlc("4h", 6 * 60), {}))
    d15 = m15(96 * 60)
    d15.index = d15.index + (end - d15.index[-1])
    d15["acc"] = 50 + np.cumsum(rng.normal(0, 0.6, len(d15)))
    monkeypatch.setattr(az, "fetch", lambda days, key=None: (d15, {}))
    daily = ohlc("D", 700)
    daily.index = daily.index.tz_localize(None).normalize()             # wie mp.fetch: ohne Zeitzone
    monkeypatch.setattr(mp, "fetch", lambda days, key=None: (daily, {}))
    d, info = sh.collect(60)
    assert not info, info
    assert d.index[-1] + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC")   # offene Kerze weg
    assert d.index.equals(px1.index[px1.index + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC")])
    assert {f"v_{k}" for k in sh.VOTES} <= set(d.columns) and d["bull"].max() >= 2
    assert d["v_k1h"].any() and d["v_k4h"].any() and d["v_phase"].dtype == bool
    assert "b_flush_s" in d and d["bear"].max() >= 1
    assert {"m_cvd_div_1h_l", "m_cvd_div_1h_s", "m_funding_4h_l"} <= set(d.columns)
    st = sh.model_states(d)
    assert "CVD-Divergenz (1h)" in " ".join(st) or any("(1h)" in k for k in st)
    assert set(st.values()) <= {"long", "short", "neutral"}


def test_main_messages(monkeypatch, tmp_path, capsys):
    """Ganzer Lauf: Bullish-, Bärisch- und Top-Nachricht genau einmal, beim zweiten Lauf nichts doppelt."""
    d = _hub()
    for c in ("v_k1h", "v_lf", "v_bids", "v_phase", "b_k1h_s", "b_k4h_s", "b_pos_s"):
        d.iloc[-1, d.columns.get_loc(c)] = True
    d = sh.score(d)
    monkeypatch.setattr(sh, "collect", lambda days=120, key=None, bt=None: (d, {}))
    monkeypatch.setattr(sa, "STATE", tmp_path / "s.json")
    sent = []
    monkeypatch.setattr(sa, "send", sent.append)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["x"])
    sa.main()
    assert any(m.startswith("🟢 BULLISH") for m in sent) and any(m.startswith("🔴 BÄRISCH") for m in sent)
    assert sum("Top-Signal" in m for m in sent) == 2
    n = len(sent)
    sa.main()
    assert len(sent) == n


def test_flips_message():
    d = _hub()
    d["m_cvd_div_1h_l"] = False
    d["m_cvd_div_1h_s"] = False
    st0 = sh.model_states(d)
    assert sh.flips({}, st0) == []                       # erster Lauf: nichts schicken
    d.iloc[-1, d.columns.get_loc("m_cvd_div_1h_l")] = True
    st1 = sh.model_states(d)
    fl = sh.flips(st0, st1)
    assert len(fl) == 1 and fl[0][2] == "long"
    m = sh.message_flips(sh.latest(d), fl)
    assert "gewechselt" in m and "LONG" in m
