"""Guardian crawler and news signals.

The response shape and rate-limit headers are checked against a real recording
(fixtures/guardian_search_recorded.json, taken from the live API on 2026-12-09). The other
pages used below are hand-built in the same shape, with invented headlines.
"""

import json
from datetime import date, datetime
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
    assert q["show-fields"] == "headline,trailText,lastModified" and q["show-tags"] == "tone" and q["page-size"] == "200"
    again = crawler(api, tmp_path).fetch_unit(TAG, date(2017, 1, 1))
    assert again.from_cache and again.articles == 2 and len(api.calls) == 2  # nothing refetched
    frame = g.load_articles(tmp_path)
    assert list(frame["title"]) == ["A", "B"] and frame["tag"].eq(TAG).all()
    assert frame["date"].iloc[0] == pd.Timestamp("2017-01-02 10:00")


RECORDING = json.loads((Path(__file__).parent / "fixtures" / "guardian_search_recorded.json").read_text(encoding="utf-8"))


def test_the_real_recorded_response_is_read_correctly(tmp_path: Path) -> None:
    body = RECORDING["body"]["response"]
    api = FakeApi({("2017-08", 1): RECORDING["body"]})
    api.headers = RECORDING["headers"]
    c = crawler(api, tmp_path)
    c._read_allowance(httpx.Response(200, headers=RECORDING["headers"]))
    assert c.remaining_today == int(RECORDING["headers"]["x-ratelimit-remaining-day"])
    c.fetch_unit(TAG, date(2017, 8, 1))  # page 1 of the recording is cached; the later pages come back empty
    frame = g.load_articles(tmp_path)
    first = body["results"][0]
    assert first["id"] in set(frame["id"]) and first["webTitle"] in set(frame["title"])
    assert frame["trail"].str.len().gt(0).any() and frame["url"].str.startswith("https://www.theguardian.com/").all()


def test_a_season_is_one_unit_cached_by_season_and_the_running_season_keeps_refreshing(tmp_path: Path) -> None:
    api = FakeApi({("2016-07", 1): page([article(1, "2016-08-20", "S1")]), ("2026-07", 1): page([article(2, "2026-12-02", "New")])})
    c = crawler(api, tmp_path)
    wanted = {"Arsenal": ["2016-2017", "2026-2027"]}
    for _ in range(2):
        units = list(c.crawl(wanted, today=date(2026, 12, 9)))
    assert [u.month for u in units] == ["2016-2017", "2026-2027"]
    assert api.calls[0]["from-date"] == "2016-07-25" and api.calls[0]["to-date"] == "2017-06-05"
    assert len(api.calls) == 3  # the finished season once, the running season on both runs
    assert (tmp_path / "football_arsenal" / "2016-2017" / "done.json").exists()
    assert not (tmp_path / "football_arsenal" / "2026-2027" / "done.json").exists()
    assert g.crawl_progress(wanted, tmp_path) == {"2016-2017": (1, 1), "2026-2027": (0, 1)}


def test_the_crawl_stops_on_the_daily_allowance_and_resumes_the_next_day(tmp_path: Path) -> None:
    seasons = [f"{y}-{y + 1}" for y in range(2016, 2022)]
    pages = {(f"{y}-07", 1): page([article(y, f"{y}-09-05", f"T{y}")]) for y in range(2016, 2022)}
    api = FakeApi(pages, remaining=27)  # each call reports one less; reserve 25 -> stops after a few calls
    c = crawler(api, tmp_path, reserve=25)
    done = []
    with pytest.raises(g.AllowanceReached):
        for unit in c.crawl({"Arsenal": seasons}, today=date(2026, 12, 9)):
            done.append(unit.month)
    assert 0 < len(done) < 6 and c.remaining_today <= 25
    calls_before = len(api.calls)
    api.remaining = 500  # a new day
    resumed = list(crawler(api, tmp_path).crawl({"Arsenal": seasons}, today=date(2026, 12, 9)))
    assert [u.month for u in resumed] == seasons
    assert sum(not u.from_cache for u in resumed) == 6 - len(done)  # finished seasons were not fetched again
    assert len(api.calls) - calls_before == 6 - len(done)


def test_a_minute_limit_429_waits_and_retries_but_an_empty_day_stops(tmp_path: Path) -> None:
    replies = iter([429, 200])
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        status = next(replies)
        headers = {"x-ratelimit-remaining-day": "400"}
        return httpx.Response(status, headers=headers, json=page([article(1, "2017-01-02", "A")]) if status == 200 else {})

    c = g.GuardianClient("k", directory=tmp_path, http=httpx.Client(transport=httpx.MockTransport(handler)),
                         sleep=sleeps.append)
    assert c.fetch_unit(TAG, date(2017, 1, 1)).articles == 1
    assert g.MINUTE_WAIT_SECONDS in sleeps
    day_over = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(429, headers={"x-ratelimit-remaining-day": "0"}, json={})))
    with pytest.raises(g.AllowanceReached):
        g.GuardianClient("k", directory=tmp_path / "x", http=day_over, sleep=lambda s: None).fetch_unit(TAG, date(2017, 1, 1))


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


def test_latest_articles_merges_season_and_month_folders_without_duplicates(tmp_path: Path) -> None:
    for label, titles in ("2026-2027", [(1, "2026-11-30")]), ("2026-12", [(1, "2026-11-30"), (2, "2026-12-05")]):
        d = tmp_path / "football_arsenal" / label
        d.mkdir(parents=True)
        (d / "page-1.json").write_text(json.dumps(page([article(n, day, f"T{n}") for n, day in titles])["response"]), encoding="utf-8")
    got = g.latest_articles(TAG, 3, tmp_path, now=datetime(2026, 12, 9, tzinfo=g.timezone.utc))
    assert [a["title"] for a in got] == ["T2", "T1"]


def test_months_and_tags() -> None:
    assert [m.isoformat() for m in g.months(date(2016, 11, 15), date(2017, 2, 1))] == ["2016-11-01", "2016-12-01", "2017-01-01", "2017-02-01"]
    assert g.TAGS["Arsenal"] == "football/arsenal" and g.TAGS["Tottenham Hotspur"].startswith("football/")
    # slugs verified against the live tags endpoint (the obvious hyphenated guesses returned no articles)
    assert g.TAGS["Wolverhampton Wanderers"] == "football/wolves" and g.TAGS["Manchester City"] == "football/manchestercity"
    assert len(set(g.TAGS.values())) == len(g.TAGS)


# ------------------------------------------------------------------ the signals


def test_tone_and_lexicon_are_transparent() -> None:
    assert ns.tone("Brilliant win delights fans") > 0 > ns.tone("Crisis deepens after dismal defeat")
    assert ns.tone("The match is on Saturday") == 0.0
    found = ns.explain("Manager under pressure as dressing room unrest grows after injury crisis")
    assert "under pressure" in found["manager_pressure"] and "dressing room" in found["squad_unrest"]
    assert "injury crisis" in found["injury_crisis"] and "pressure" in found["negative_words"]


def frame(rows: list[tuple[str, str, str]], *, guarded: bool = False, **extra) -> pd.DataFrame:
    """Articles as load_articles returns them. Default: ordinary articles edited an hour after publication."""
    df = pd.DataFrame([(TAG, f"id{i}", d, t, tr, f"https://x/{i}") for i, (d, t, tr) in enumerate(rows)],
                      columns=["tag", "id", "date", "title", "trail", "url"])
    df["date"] = pd.to_datetime(df["date"])
    df["type"], df["tones"], df["modified"] = "article", [("tone/news",)] * len(df), df["date"] + pd.Timedelta(hours=1)
    for col, value in extra.items():
        df[col] = value
    return df if guarded else ns.annotate(df).sort_values("date")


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


# ------------------------------------------------------------------ the leakage guard

TAGGED = json.loads((Path(__file__).parent / "fixtures" / "guardian_tagged_recorded.json").read_text(encoding="utf-8"))["articles"]


def cached_from_recording(tmp_path: Path) -> pd.DataFrame:
    """The recorded articles stored exactly as the crawler caches them, read back with load_articles."""
    folder = tmp_path / "football_arsenal" / "2017-2018"
    folder.mkdir(parents=True)
    body = {"results": list(TAGGED.values()), "pages": 1}
    (folder / "page-1.json").write_text(json.dumps(body), encoding="utf-8")
    return g.load_articles(tmp_path)


def test_a_recorded_live_blog_and_match_report_are_excluded(tmp_path: Path) -> None:
    articles = cached_from_recording(tmp_path)
    by_title = {a["webTitle"]: a for a in TAGGED.values()}
    live = next(t for t, a in by_title.items() if a["type"] == "liveblog")
    assert "as it happened" in live  # the real Arsenal 4-3 Leicester live blog
    assert TAGGED["liveblog"]["type"] == "liveblog"
    assert "tone/matchreports" in {t["id"] for t in TAGGED["matchreport"]["tags"]}
    reasons = dict(zip(articles["title"], ns.guard_reasons(articles)))
    assert reasons[TAGGED["liveblog"]["webTitle"]] == "liveblog"
    assert reasons[TAGGED["matchreport"]["webTitle"]] == "tone_tag"
    assert reasons[TAGGED["other"]["webTitle"]] == ""
    assert set(ns.eligible(articles)["title"]) == {TAGGED["other"]["webTitle"]}


def test_last_modified_is_ignored_and_publication_time_decides(tmp_path: Path) -> None:
    articles = cached_from_recording(tmp_path)
    assert (articles["modified"] > pd.Timestamp("2017-08-12")).all()  # real last-modified dates are 2018-2024
    ordinary = articles[articles["title"] == TAGGED["other"]["webTitle"]].assign(date=pd.Timestamp("2017-08-15 10:00"))
    m = pd.DataFrame({"match_id": [1], "date": [pd.Timestamp("2017-08-19")], "home_team": ["Arsenal"], "away_team": ["Chelsea"],
                      "kickoff": [pd.Timestamp("2017-08-19 11:30")], "season": ["2017-2018"]})
    tags = {"Arsenal": TAG, "Chelsea": "football/chelsea"}
    t = ns.signals_table(m, ordinary, tags)
    assert t.loc[1, "news_n_h"] == 1  # edited years later, still usable: it was published before the match
    after = ordinary.assign(date=pd.Timestamp("2017-08-19 12:00"))  # published after the 11:30 kick-off, same day
    assert ns.signals_table(m, after, tags).loc[1, "news_n_h"] == 0
    before_kickoff = ordinary.assign(date=pd.Timestamp("2017-08-19 09:00"))  # match day but before kick-off: allowed
    assert ns.signals_table(m, before_kickoff, tags).loc[1, "news_n_h"] == 1
    unknown = m.assign(kickoff=pd.NaT)  # no kick-off time: nothing from the match day itself
    assert ns.signals_table(unknown, before_kickoff, tags).loc[1, "news_n_h"] == 0


def test_articles_cached_without_tags_are_unverifiable_but_a_missing_edit_time_is_fine() -> None:
    arts = frame([("2017-03-15", "Fine", ""), ("2017-03-16", "Fine", ""), ("2017-03-17", "Fine", "")], guarded=True)
    arts["tones"] = [None, ("tone/news",), ("tone/news",)]
    arts["modified"] = [arts["date"][0], pd.NaT, arts["date"][2]]
    assert list(ns.guard_reasons(arts)) == ["unverifiable", "", ""]


def test_guard_report_counts_removals_per_season() -> None:
    arts = frame([("2016-09-10", "a", ""), ("2016-09-11", "b", ""), ("2016-09-12", "c", ""), ("2017-09-10", "d", "")], guarded=True)
    arts["type"] = ["liveblog", "article", "article", "article"]
    arts["tones"] = [("tone/minutebyminute",), ("tone/matchreports",), ("tone/news",), None]
    report = ns.guard_report(arts)
    assert report.loc["2016-2017"].to_dict() == {"cached": 3, "liveblog": 1, "tone_tag": 1, "unverifiable": 0, "kept": 1}
    assert report.loc["2017-2018"].to_dict() == {"cached": 1, "liveblog": 0, "tone_tag": 0, "unverifiable": 1, "kept": 0}


def test_the_older_cache_layout_is_refetched_and_not_counted_as_done(tmp_path: Path) -> None:
    folder = tmp_path / "football_arsenal" / "2016-2017"
    folder.mkdir(parents=True)
    (folder / "page-1.json").write_text(json.dumps(page([article(1, "2016-09-01", "Old")])["response"]), encoding="utf-8")
    (folder / "done.json").write_text(json.dumps({"articles": 1, "pages": 1}), encoding="utf-8")  # schema 1: no marker field
    assert g.crawl_progress({"Arsenal": ["2016-2017"]}, tmp_path) == {"2016-2017": (0, 1)}
    api = FakeApi({("2016-07", 1): page([article(2, "2016-09-02", "New")])})
    unit = crawler(api, tmp_path).fetch_season(TAG, "2016-2017")
    assert not unit.from_cache and len(api.calls) == 1
    assert g.crawl_progress({"Arsenal": ["2016-2017"]}, tmp_path) == {"2016-2017": (1, 1)}


# ------------------------------------------------------------------ the text leak filter

OPP = ["Chelsea", "Chelsea FC"]


@pytest.mark.parametrize("text,expected", [
    ("Arsenal 2-1 Chelsea: full report", True),                       # the final score beside the opponent
    ("Chelsea went down 1\u20132 at the Emirates", True),             # en dash, other way round
    ("Arsenal beat Chelsea at the weekend", True),                    # result phrases
    ("Arsenal lost to Chelsea", True),
    ("Arsenal drew with Chelsea", True),
    ("Arsenal 12-1 Chelsea", False),                                  # a different score
    ("Arsenal 3-0 Burnley, Chelsea next", False),                    # the score belongs to another match
    ("Arsenal host Chelsea on Sunday", False),
    ("2-1" + " lorem ipsum" * 40 + " Chelsea", False),                # more than 200 characters apart
])
def test_text_leak_rules(text: str, expected: bool) -> None:
    assert ns.leaks_result(text, OPP, 2, 1) is expected


def test_the_opponent_names_come_from_the_club_name_and_its_aliases() -> None:
    assert ns.name_variants("Leeds United", "LEE", []) == ["Leeds United", "Leeds"]
    assert "Man Utd" in ns.name_variants("Manchester United", "MUN", ["Man Utd"])
    assert "Manchester" not in ns.name_variants("Manchester City", "MCI", [])  # ambiguous stems are not used


def test_the_text_filter_drops_leaking_articles_per_match_and_counts_them_per_season() -> None:
    arts = frame([("2017-03-15 10:00", "Dressing room rift at the club", ""),
                  ("2017-03-16 10:00", "Arsenal 2-1 Chelsea: how the match was won", "A big night"),
                  ("2017-03-17 10:00", "Arsenal beat Chelsea, says injury crisis boss", "")], guarded=True)
    m = pd.DataFrame({"match_id": [1, 2], "date": [pd.Timestamp("2017-03-18")] * 2, "home_team": ["Arsenal", "Arsenal"],
                      "away_team": ["Chelsea", "Burnley"], "home_goals": [2, 0], "away_goals": [1, 0],
                      "season": ["2016-2017"] * 2})
    tags = {"Arsenal": TAG, "Chelsea": "football/chelsea", "Burnley": "football/burnley"}
    t = ns.signals_table(m, arts, tags, names={"Chelsea": OPP, "Burnley": ["Burnley"], "Arsenal": ["Arsenal"]})
    assert t.loc[1, "news_n_h"] == 1 and t.loc[1, "news_squad_unrest_h"] > 0 and t.loc[1, "news_injury_crisis_h"] == 0
    assert t.loc[2, "news_n_h"] == 3  # against Burnley (0-0) none of the three leaks
    assert t.attrs["text_leak_dropped"] == {"2016-2017": {"uses": 2, "articles": 2}}


def test_the_canary_window_uses_only_articles_eight_to_fourteen_days_before() -> None:
    arts = frame([("2017-03-02 10:00", "Dressing room rift", ""),   # 16 days before: outside
                  ("2017-03-06 10:00", "Dressing room rift", ""),   # 12 days: canary only
                  ("2017-03-12 10:00", "Dressing room rift", ""),   # 6 days: the real window
                  ], guarded=True)
    m = pd.DataFrame({"match_id": [1], "date": [pd.Timestamp("2017-03-18")], "home_team": ["Arsenal"], "away_team": ["Chelsea"]})
    tags = {"Arsenal": TAG, "Chelsea": "football/chelsea"}
    assert ns.signals_table(m, arts, tags).loc[1, "news_n_h"] == 1
    assert ns.signals_table(m, arts, tags, window_days=(8, 14)).loc[1, "news_n_h"] == 1
    both = ns.signals_table(m, arts.iloc[[0, 2]], tags, window_days=(8, 14))
    assert both.loc[1, "news_n_h"] == 0  # the article 6 days before is never in the 8-14 day window


def test_a_dropped_connection_is_retried_and_a_persistent_one_is_reported(tmp_path: Path) -> None:
    attempts = []

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        return httpx.Response(200, json=page([article(1, "2017-01-02", "A")]))

    c = g.GuardianClient("k", directory=tmp_path, http=httpx.Client(transport=httpx.MockTransport(flaky)), sleep=lambda s: None)
    assert c.fetch_unit(TAG, date(2017, 1, 1)).articles == 1 and len(attempts) == 3

    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    dead = g.GuardianClient("k", directory=tmp_path / "d", http=httpx.Client(transport=httpx.MockTransport(down)), sleep=lambda s: None)
    with pytest.raises(g.GuardianError, match="could not reach"):
        dead.fetch_unit(TAG, date(2017, 1, 1))
