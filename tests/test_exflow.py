import numpy as np
import pandas as pd

from src.crypto import exflow as ex


def _d(n=900, seed=1):
    ix = pd.date_range("2022-01-01", periods=n, freq="D")
    r = np.random.default_rng(seed)
    p = 30000 * np.exp(np.cumsum(r.normal(0, 0.03, n)))
    fin, fout = r.gamma(5, 4000, n), r.gamma(5, 4000, n)
    return pd.DataFrame({"PriceUSD": p, "FlowInExNtv": fin, "FlowOutExNtv": fout,
                         "SplyExNtv": 2.8e6 + np.cumsum(fin - fout)}, index=ix)


def test_outflow_spike_episodes_and_no_lookahead():
    d = _d()
    d.loc[d.index[500], "FlowOutExNtv"] += 200000          # riesiger Abfluss
    d.loc[d.index[503], "FlowOutExNtv"] += 200000          # gleiche Episode (< 10 Tage)
    f = ex.features(d)
    assert f["start_out"].iloc[500] and not f["start_out"].iloc[503]
    assert f["active_out"].iloc[500:507].all()
    # z nutzt nur Vergangenheit: Zukunft ändern ändert z am Tag 500 nicht
    d2 = d.copy()
    d2.loc[d2.index[600:], "FlowInExNtv"] *= 5
    assert np.isclose(ex.features(d2)["netz"].iloc[500], f["netz"].iloc[500])
    # Ziel: Einstieg am Folgetag
    assert np.isclose(f["f7"].iloc[500], d["PriceUSD"].iloc[508] / d["PriceUSD"].iloc[501] - 1)


def test_evaluate_and_freeze_hash():
    f = ex.features(_d())
    r = ex.evaluate(f, "2022", None)
    assert set(r) == {"Signale", "7 T. höher", "Ø 7 T.", "Normal höher", "Ø normal"}
    assert ex.rules_hash() == ex.FREEZE_HASH, "Regel geändert → Forward-Test ungültig (Freeze bewusst neu setzen)"
