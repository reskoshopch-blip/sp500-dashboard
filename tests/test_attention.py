import numpy as np
import pandas as pd

from src.crypto import attention as at


def _data(n=1600, seed=3):
    ix = pd.date_range("2019-01-01", periods=n, freq="D")
    r = np.random.default_rng(seed)
    close = pd.Series(30000 * np.exp(np.cumsum(r.normal(0, 0.03, n))), index=ix)
    wiki = pd.Series(np.exp(10 + r.normal(0, 0.1, n)), index=ix)
    return close, wiki


def test_spike_uses_previous_day_and_context():
    close, wiki = _data()
    i = 1200
    wiki.iloc[i] *= 20                                   # riesige Aufmerksamkeit am Tag i
    close.iloc[i - 30:i + 2] = close.iloc[i - 30]        # Kurs am Hoch → Euphorie
    d = at.build(wiki, close)
    assert not d["start"].iloc[i]                        # erst am Folgetag bekannt
    assert d["start"].iloc[i + 1] and d["ctx"].iloc[i + 1] == "euphorie"


def test_panic_context_and_stats():
    close, wiki = _data()
    i = 1300
    close.iloc[i - 10:] = close.iloc[i - 10:] * np.r_[np.linspace(1, 0.7, 10), np.full(len(close) - i, 0.7)]
    wiki.iloc[i - 1] *= 20
    d = at.build(wiki, close)
    assert d["start"].iloc[i] and d["ctx"].iloc[i] == "panik"
    t = at.stats(d)
    assert {"Euphorie", "Panik"} <= {x.split()[1].split("-")[0] for x in t["Lage"] if " " in x}
    s = at.status(d.iloc[: i + 3])
    assert s["active"] and s["ctx"] == "panik"
