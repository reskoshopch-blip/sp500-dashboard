import pandas as pd

from src.geo import incidents as inc


def _arts():
    now = pd.Timestamp.now(tz="UTC")
    f = lambda h: (now - pd.Timedelta(hours=h)).strftime("%Y%m%dT%H%M%SZ")  # noqa: E731
    return [
        {"title": "Houthis claim missile attack on oil tanker in Red Sea", "seendate": f(2), "url": "u1",
         "domain": "reuters.com"},
        {"title": "Houthis claim missile attack on oil tanker in Red Sea!", "seendate": f(3), "url": "u2",
         "domain": "x.com"},
        {"title": "Iran's IRGC seizes foreign tanker near Strait of Hormuz", "seendate": f(5), "url": "u3",
         "domain": "apnews.com"},
        {"title": "US Navy destroyer escorts ships through Hormuz", "seendate": f(30), "url": "u4", "domain": "a.com"},
        {"title": "Tanker rates jump as shipping reroutes around Africa", "seendate": f(50), "url": "u5",
         "domain": "b.com"},
    ]


def test_classify_and_dedupe():
    df = inc.to_frame(_arts())
    assert len(df) == 4                                  # Duplikat-Titel entfernt
    cat = dict(zip(df["url"], df["kategorie"]))
    assert cat["u1"] == "🔴 Angriff" and cat["u3"] == "🟠 Beschlagnahmt"
    assert cat["u4"] == "🟡 Militär / Warnung" and cat["u5"] == "⚪ Schifffahrt / Markt"
    assert df.loc[df["url"] == "u1", "huthi"].item()
    s = inc.summary(df, 24)
    assert s["angriffe"] == 1 and s["beschlagnahmt"] == 1 and s["huthi"] == 1


def test_fetch_with_fake_client(monkeypatch):
    class R:
        status_code = 200
        text = "{}"

        def json(self):
            return {"articles": _arts()}

    class C:
        def get(self, url, params):
            return R()
    monkeypatch.setattr(inc.time, "sleep", lambda s: None)
    df = inc.fetch(client=C())
    assert len(df) == 4
