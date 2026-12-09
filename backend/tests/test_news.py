"""Guardian crawler and news signals.

NOTE: no GUARDIAN_API_KEY was available when this was written, so the response shape below is
built by hand from the Open Platform documentation (response.results[].webPublicationDate /
webTitle / webUrl / fields.trailText, pages, and a daily-allowance header). It is NOT a recording
of a live response; the first real crawl should be checked against it.
"""

import json
from datetime import date
from pathlib import Path

import httpx
import pandas as pd
import pytest

from app.ml import news_signals as ns
from app.services import guardian_api as g

TAG = "football/arsenal"


def article(n: int, day: str, title: str, trail: str = "") -> dict:
    return {"id": f"football/{day}/story-{n}", "type": "article", "sectionId": "football", "webPublicationDate": f"{day}T10:00:00Z",
            "webTitle": title, "webUrl": f"https://www.theguardian.com/football/{day}/story-{n}",
            "apiUrl": f"https://content.guardianapis.com/football/{day}/story-{n}", "fields": {"headline": title, "trailText": trail}}


def page(results: list[dict], current: int = 1, pages: int = 1) -> dict:
    return {"response": {"status": "ok", "total": len(results), "pageSize": 200, "currentPage": current, "pages": pages,
                         "results": results}}


class FakeApi:
    """Serves pages by (month, page number) and counts calls; remaining = daily allowance header."""

    def __init__(self, pages: dict[tuple[str, int], dict], remaining: int | None = 500, status: int = 200) -> None:
        self.pages, self.remaining, self.status, self.calls = pages, remaining, status, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        q = dict(request.url.params)
        self.calls.append(q)
        headers = {"X-RateLimit-Remaining-Day": str(self.remaining)} if self.remaining is not None else {}
        if self.remaining is not None:
            self.remaining -= 1
        if self.status != 200:
            return httpx.Response(self.status, headers=headers, text="x")
        month = q["from-date"][:7]
        return httpx.Response(200, headers=headers, json=self.pages.get((month, int(q["page"])), page([])))

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def crawler(api: FakeApi, tmp_path: Path, key: str = "test-key", **kw) -> g.GuardianClient:
    return g.GuardianClient(key, directory=tmp_path, http=api.client(), sleep=lambda s: None, **kw)


# ------------------------------------------------------------------ the crawler


def test_a_key_is_required() -> None:
    with pytest.raises(g.MissingGuardianKeyError):
        g.GuardianClient("").fetch_unit(TAG, date(2017, 1, 1))


def test_a_month_is_fetched_page_by_page_with_the_right_query_and_cached(tmp_path: Path) -> None:
    api = FakeApi({("2017-01", 1): page([article(1, "2017-01-02", "A")], 1, 2), ("2017-01", 2): page([article(2, "2017-01-20", "B")], 2, 2)})
    c = crawler(api, tmp_path)
    r = c.fetch_unit(TAG, date(2017, 1, 1))
    assert (r.articles, r.pages, r.from_cache) == (2, 2, False) and len(api.calls) == 2
    q = api.calls[0]
    assert (q["section"], q["tag"], q["from-date"], q["to-date"], q["order-by"]) == ("football", TAG, "2017-01-01", "2017-01-31", "oldest")
    assert q["show-fields"] == "headline,trailText" and q["page-size"] == "200"
    again = crawler(api, tmp_path).fetch_unit(TAG, date(2017, 1, 1))
    assert again.from_cache and again.articles == 2 and len(api.calls) == 2  # nothing refetched
    frame = g.load_articles(tmp_path)
    assert list(frame["title"]) == ["A", "B"] and frame["tag"].eq(TAG).all()
    assert frame["date"].iloc[0] == pd.Timestamp("2017-01-02 10:00")


def test_the_running_month_is_never_marked_done_so_it_keeps_refreshing(tmp_path: Path) -> None:
    api = FakeApi({("2026-12", 1): page([article(1, "2026-12-02", "New")])})
    c = crawler(api, tmp_path)
    list(c.crawl(["Arsenal"], date(2026, 12, 1), date(2026, 12, 9), today=date(2026, 12, 9)))
    list(c.crawl(["Arsenal"], date(2026, 12, 1), date(2026, 12, 9), today=date(2026, 12, 9)))
    assert len(api.calls) == 2 and not (tmp_path / "football_arsenal" / "2026-12" / "done.json").exists()


def test_the_crawl_stops_on_the_daily_allowance_and_resumes_the_next_day(tmp_path: Path) -> None:
    pages = {(f"2017-{m:02d}", 1): page([article(m, f"2017-{m:02d}-05", f"T{m}")]) for m in range(1, 7)}
    api = FakeApi(pages, remaining=27)  # each call reports one less; reserve 25 -> stops after three calls
    c = crawler(api, tmp_path, reserve=25)
    done = []
    with pytest.raises(g.AllowanceReached):
        for unit in c.crawl(["Arsenal"], date(2017, 1, 1), date(2017, 6, 30), today=date(2026, 12, 9)):
            done.append(unit.month)
    assert 0 < len(done) < 6 and c.remaining_today <= 25
    calls_before = len(api.calls)
    api.remaining = 500  # a new day
    resumed = list(crawler(api, tmp_path).crawl(["Arsenal"], date(2017, 1, 1), date(2017, 6, 30), today=date(2026, 12, 9)))
    assert [u.month for u in resumed] == [f"2017-0{m}" for m in range(1, 7)]
    assert sum(not u.from_cache for u in resumed) == 6 - len(done)  # finished months were not fetched again
    assert len(api.calls) - calls_before == 6 - len(done)


def test_429_means_resume_later_and_other_errors_are_reported(tmp_path: Path) -> None:
    with pytest.raises(g.AllowanceReached):
        crawler(FakeApi({}, status=429), tmp_path).fetch_unit(TAG, date(2017, 1, 1))
    with pytest.raises(g.GuardianError, match="rejected the key"):
        crawler(FakeApi({}, status=401), tmp_path).fetch_unit(TAG, date(2017, 1, 1))
    with pytest.raises(g.GuardianError, match="500"):
        crawler(FakeApi({}, status=500), tmp_path).fetch_unit(TAG, date(2017, 1, 1))
    bad = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"oops": 1})))
    with pytest.raises(g.GuardianError, match="shape"):
        g.GuardianClient("k", directory=tmp_path, http=bad, sleep=lambda s: None).fetch_unit(TAG, date(2017, 2, 1))
    assert not list(tmp_path.rglob("done.json"))  # nothing marked done after failures


def test_months_and_tags() -> None:
    assert [m.isoformat() for m in g.months(date(2016, 11, 15), date(2017, 2, 1))] == ["2016-11-01", "2016-12-01", "2017-01-01", "2017-02-01"]
    assert g.TAGS["Arsenal"] == "football/arsenal" and g.TAGS["Tottenham Hotspur"].startswith("football/")


# ------------------------------------------------------------------ the signals


def test_tone_and_lexicon_are_transparent() -> None:
    assert ns.tone("Brilliant win delights fans") > 0 > ns.tone("Crisis deepens after dismal defeat")
    assert ns.tone("The match is on Saturday") == 0.0
    found = ns.explain("Manager under pressure as dressing room unrest grows after injury crisis")
    assert "under pressure" in found["manager_pressure"] and "dressing room" in found["squad_unrest"]
    assert "injury crisis" in found["injury_crisis"] and "pressure" in found["negative_words"]


def frame(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    df = pd.DataFrame([(TAG, f"id{i}", d, t, tr, f"https://x/{i}") for i, (d, t, tr) in enumerate(rows)],
                      columns=["tag", "id", "date", "title", "trail", "url"])
    df["date"] = pd.to_datetime(df["date"])
    return ns.annotate(df).sort_values("date")


def test_only_the_seven_days_before_the_match_day_count() -> None:
    day = pd.Timestamp("2017-03-18")
    f = frame([
        ("2017-03-10 23:59", "Manager under pressure", ""),   # 8 days before: too old
        ("2017-03-11 00:00", "Manager under pressure", ""),   # exactly 7 days: counts
        ("2017-03-17 23:59", "Manager under pressure", ""),   # last moment before: counts
        ("2017-03-18 09:00", "Manager under pressure", ""),   # match day itself: never used
        ("2017-03-19 09:00", "Manager under pressure", ""),   # after the match
    ])
    s = ns.signals_for(f, day, [day])
    assert s["n_articles"] == 2 and s["manager_pressure"] == pytest.approx(2 / (2 + ns.PRIOR_ARTICLES))
    changed = frame([("2017-03-11 00:00", "Manager under pressure", ""), ("2017-03-17 23:59", "Manager under pressure", ""),
                     ("2017-03-18 09:00", "Great win", ""), ("2017-03-25 09:00", "Sacked!", "")])
    assert ns.signals_for(changed, day, [day])["manager_pressure"] == s["manager_pressure"]  # later text cannot change it


def test_each_signal_and_shrinkage() -> None:
    day = pd.Timestamp("2017-03-18")
    f = frame([("2017-03-15", "Dressing room rift at the club", ""), ("2017-03-16", "Injury crisis deepens", "Three ruled out"),
               ("2017-03-17", "Brilliant superb win", "")])
    s = ns.signals_for(f, day, [day])
    assert s["squad_unrest"] == pytest.approx(1 / 8) and s["injury_crisis"] == pytest.approx(1 / 8)
    assert s["manager_pressure"] == 0.0 and s["new_manager"] == 0.0
    one = ns.signals_for(frame([("2017-03-17", "Manager under pressure", "")]), day, [day])
    assert one["manager_pressure"] < 0.2  # a single article cannot make a crisis
    none = ns.signals_for(frame([("2017-01-01", "Old news", "")]), day, [day])
    assert none["n_articles"] == 0 and none["overall_tone"] == 0.0 and none["manager_pressure"] == 0.0


def test_new_manager_covers_the_first_five_matches_after_an_appointment_headline() -> None:
    f = frame([("2017-02-01", "Club appoint Smith as new manager", ""), ("2017-02-02", "Smith takes charge: first interview", "")])
    played = [pd.Timestamp(d) for d in ("2017-01-20", "2017-02-04", "2017-02-11", "2017-02-18", "2017-02-25", "2017-03-04", "2017-03-11", "2017-03-18")]
    flags = [ns.signals_for(f, d, played)["new_manager"] for d in played]
    # matches 1-5 after 1 Feb (4 Feb .. 4 Mar) are new-manager matches, 11 Mar is the sixth
    assert flags == [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    assert len(ns.appointment_events(f)) == 1  # two headlines within a month are one event


def test_signals_table_covers_both_teams_and_handles_clubs_without_articles() -> None:
    arts = frame([("2017-03-16", "Manager under pressure", ""), ("2017-03-17", "Injury crisis", "")])
    m = pd.DataFrame({"match_id": [1], "date": [pd.Timestamp("2017-03-18")], "home_team": ["Arsenal"], "away_team": ["Chelsea"]})
    t = ns.signals_table(m, arts, {"Arsenal": TAG, "Chelsea": "football/chelsea"})
    assert t.loc[1, "news_manager_pressure_h"] > 0 and t.loc[1, "news_injury_crisis_h"] > 0 and t.loc[1, "news_n_h"] == 2
    assert t.loc[1, "news_manager_pressure_a"] == 0.0 and t.loc[1, "news_n_a"] == 0 and t.loc[1, "news_n30_a"] == 0
    empty = ns.signals_table(m, pd.DataFrame(), {"Arsenal": TAG})
    assert (empty.filter(like="news_manager").to_numpy() == 0).all()
    live = ns.latest_signals(arts.assign(tag=TAG), "Arsenal", TAG, [], pd.Timestamp("2017-03-18"))
    assert live["manager_pressure"] == t.loc[1, "news_manager_pressure_h"]  # the live side is the same code
