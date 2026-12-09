"""Team-level news signals from Guardian headlines, using only articles published before a match.

For a team and a match on day D the signals use articles tagged with that club published in
the 7 days before D (strictly before D 00:00 UTC: a match-day article is never used). They
are deliberately simple and readable: a phrase lexicon and a small word-list sentiment score,
both below. Nothing is learned from text. Each signal describes the TEAM; no player is
identified or stored, only counts of articles whose headline or standfirst contains a phrase.

  manager_pressure  share of articles about the manager's position (sack, under pressure, ...)
  new_manager       1 during the first NEW_MANAGER_MATCHES matches after an appointment headline
  squad_unrest      share of articles about rows, rifts, transfer requests
  injury_crisis     share of articles about injuries and absences
  overall_tone      mean word-list sentiment of headline and standfirst, -1 .. +1

Shares are hits / (articles + PRIOR_ARTICLES), so a team with a single article cannot score 1.
No articles in the week gives 0 for every signal (the neutral value).

Leakage guard. A live blog or a match report describes the match itself, so for every match an
article is used only if

  * it is not a live blog (type "liveblog") and has no tone tag in EXCLUDED_TONES
    (tone/minutebyminute, tone/matchreports);
  * its webPublicationDate is before kick-off (before the start of the match day when the
    kick-off time is unknown). lastModified is IGNORED: the Guardian re-saves old articles years
    later, so it says nothing about what the text said before the match;
  * it carries its tone tags (an article cached without them cannot be checked: "unverifiable");
  * its text does not give away the result: for the match it is used for, an article is dropped
    if its headline or standfirst contains the final score as a scoreline ("2-1", "2-1" with an
    en dash, either order) within TEXT_LEAK_CHARS characters of the opponent's name, or a phrase
    like "beat <opponent>", "lost to <opponent>", "drew with <opponent>".
`guard_report` counts what the static rules remove per season; `signals_table` counts the
text-filter drops per season in `attrs["text_leak_dropped"]`.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

LOOKBACK_DAYS = 7
PRIOR_ARTICLES = 5.0
NEW_MANAGER_MATCHES = 5
APPOINTMENT_MERGE_DAYS = 30  # headlines about one appointment within this span are one event
SIGNALS = ("manager_pressure", "new_manager", "squad_unrest", "injury_crisis", "overall_tone")
EXCLUDED_TONES = ("tone/minutebyminute", "tone/matchreports")
GUARD_REASONS = ("liveblog", "tone_tag", "unverifiable")
TEXT_LEAK_CHARS = 200
RESULT_VERBS = r"(?:beat|defeated|beaten by|lost to|drew with)"
GENERIC_SUFFIXES = (" City", " Town", " FC", " AFC", " United", " Albion", " Wanderers")
AMBIGUOUS_STEMS = frozenset({"Manchester"})  # "Manchester" alone could be either club

PHRASES: dict[str, tuple[str, ...]] = {
    "manager_pressure": (
        "under pressure", "pressure on", "sacked", "sack ", "sacking", "job on the line", "his future", "future at the club",
        "on the brink", "fighting for his job", "lose his job", "axed", "dismissed", "calls for", "out of a job",
        "time is up", "must go", "vote of confidence", "backing for", "relegation fears", "relegation battle",
    ),
    "squad_unrest": (
        "dressing room", "unrest", " rift", "bust-up", "fall-out", "falling out", "unhappy", "transfer request",
        "wants to leave", "revolt", "mutiny", "discontent", "infighting", "feud", "training-ground row",
        "training ground row", "refuses to", "dropped after",
    ),
    "injury_crisis": (
        "injury crisis", "injury list", "injury blow", "injury concern", "injury worr", "injury problem", "ruled out",
        "sidelined", "out for", "doubt for", "doubts over", "setback", "miss the rest", "long-term", "injuries",
        "injured", "fitness doubt", "unavailable", "suspended",
    ),
}
APPOINTMENT_PHRASES = (
    "appointed", "new manager", "new head coach", "new boss", "takes charge", "named as manager", "named manager",
    "unveiled as", "announced as manager", "first game in charge", "first match in charge", "interim manager",
    "caretaker manager", "caretaker boss", "interim boss",
)

# A tiny football-flavoured sentiment word list (own words; not a trained model).
POSITIVE = frozenset("""
win wins won victory triumph thrash thrashes hammer hammers beat beats comeback brilliant superb stunning
delight delighted joy hero heroes boost boosted return returns back fit confident impressive improve improved
strong dominant unbeaten top leaders praise praised relief fine flying shine shines rise rises soar soars
signing extend extends renewed secure secures glory great good best happy hope optimism optimistic
""".split())
NEGATIVE = frozenset("""
loss lose loses lost defeat defeated beaten thrashed humiliated humiliation crisis chaos collapse collapses
disaster disastrous woe woes struggle struggles struggling poor awful worst anger angry fury furious blow
injury injured injuries sacked sack sacking pressure doubt doubts fear fears relegation slump slumps
trouble troubles row rift unrest unhappy concern concerns worry worries setback miss misses missing out
ban banned suspended suspension red rejected refuse refuses bleak dismal dire shock shocked
""".split())

_WORD = re.compile(r"[a-z']+")


def explain(text: str) -> dict[str, list[str]]:
    """Which phrases of each signal a text contains (for auditing the lexicon on real headlines)."""
    t = " " + text.lower() + " "
    found = {sig: [p for p in phrases if p in t] for sig, phrases in PHRASES.items()}
    found["appointment"] = [p for p in APPOINTMENT_PHRASES if p in t]
    words = _WORD.findall(t)
    found["positive_words"] = [w for w in words if w in POSITIVE]
    found["negative_words"] = [w for w in words if w in NEGATIVE]
    return found


def tone(text: str) -> float:
    """Word-list sentiment, -1 .. +1: (positive - negative) / (positive + negative + 3)."""
    words = _WORD.findall(text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    return (pos - neg) / (pos + neg + 3.0)


def annotate(articles: pd.DataFrame) -> pd.DataFrame:
    """Add one 0/1 column per phrase signal, `appointment` (headline only) and `tone` to an article frame."""
    out = articles.copy()
    text = (out["title"].fillna("") + ". " + out["trail"].fillna("")).str.lower()
    padded = " " + text + " "
    for sig, phrases in PHRASES.items():
        out[sig] = padded.map(lambda t, ph=phrases: any(p in t for p in ph)).astype(float)
    out["appointment"] = (" " + out["title"].fillna("").str.lower() + " ").map(
        lambda t: any(p in t for p in APPOINTMENT_PHRASES)
    ).astype(float)
    out["tone"] = text.map(tone)
    return out


def appointment_events(articles: pd.DataFrame) -> list[pd.Timestamp]:
    """Dates of managerial appointments: appointment headlines, merged within APPOINTMENT_MERGE_DAYS."""
    days = sorted(articles.loc[articles["appointment"] > 0, "date"].dt.normalize().unique())
    events: list[pd.Timestamp] = []
    for d in days:
        if not events or (d - events[-1]).days > APPOINTMENT_MERGE_DAYS:
            events.append(pd.Timestamp(d))
    return events


def guard_reasons(articles: pd.DataFrame) -> pd.Series:
    """Why each article is excluded by the match-independent rules ("" when it passes them)."""
    reason = pd.Series("", index=articles.index, dtype=object)
    unverifiable = articles["tones"].isna()  # lastModified is deliberately not used
    tone_tag = articles["tones"].map(lambda t: isinstance(t, tuple) and any(x in EXCLUDED_TONES for x in t))
    reason[unverifiable] = "unverifiable"
    reason[tone_tag] = "tone_tag"
    reason[articles["type"] == "liveblog"] = "liveblog"  # last assignment wins: the most specific reason
    return reason


def eligible(articles: pd.DataFrame) -> pd.DataFrame:
    """The articles that pass the match-independent guard rules."""
    if articles.empty:
        return articles
    return articles[guard_reasons(articles) == ""]


def season_of(dates: pd.Series) -> pd.Series:
    """Season label ("2016-2017") of a date: a season starts in July."""
    year = dates.dt.year - (dates.dt.month < 7).astype(int)
    return year.astype(str) + "-" + (year + 1).astype(str)


def guard_report(articles: pd.DataFrame) -> pd.DataFrame:
    """Per season (rows): cached articles, removed per reason, kept by the static rules."""
    if articles.empty:
        return pd.DataFrame(columns=["cached", *GUARD_REASONS, "kept"])
    reason = guard_reasons(articles)
    table = pd.crosstab(season_of(articles["date"]), reason).reindex(columns=["", *GUARD_REASONS], fill_value=0)
    table = table.rename(columns={"": "kept"})
    table.insert(0, "cached", table.sum(axis=1))
    return table[["cached", *GUARD_REASONS, "kept"]]


def name_variants(name: str, short_name: str | None = None, aliases: list[str] | None = None) -> list[str]:
    """Spellings of a club's name used to find it in text (case-insensitive, at least 4 characters)."""
    found = {name, short_name or "", *(aliases or [])}
    for suffix in GENERIC_SUFFIXES:
        stem = name[: -len(suffix)] if name.endswith(suffix) else ""
        if stem and stem not in AMBIGUOUS_STEMS:
            found.add(stem)
    return sorted((v for v in found if len(v) >= 4), key=len, reverse=True)


def _scorelines(home_goals: int, away_goals: int) -> re.Pattern:
    """The final score written either way round, with a hyphen, en dash or similar between the numbers."""
    forms = {(str(home_goals), str(away_goals)), (str(away_goals), str(home_goals))}
    body = "|".join(rf"{a}\s*[-‐-―]\s*{b}" for a, b in forms)
    return re.compile(rf"(?<![\d.])(?:{body})(?![\d])")


def leaks_result(text: str, opponent_names: list[str], home_goals: int | None, away_goals: int | None) -> bool:
    """True if `text` gives away this match's result in relation to the opponent.

    Either the final score appears as a scoreline within TEXT_LEAK_CHARS characters of an
    opponent's name, or a result phrase ("beat X", "lost to X", "drew with X", ...) names the opponent.
    """
    if not opponent_names or not text:
        return False
    opponent = "(?:" + "|".join(re.escape(n) for n in opponent_names) + ")"
    lowered = text
    if re.search(rf"\b{RESULT_VERBS}\s+(?:the\s+)?{opponent}", lowered, flags=re.IGNORECASE):
        return True
    if home_goals is None or away_goals is None or pd.isna(home_goals) or pd.isna(away_goals):
        return False
    score = _scorelines(int(home_goals), int(away_goals))
    score_spans = [m.span() for m in score.finditer(lowered)]
    if not score_spans:
        return False
    for m in re.finditer(opponent, lowered, flags=re.IGNORECASE):
        if any(s0 - TEXT_LEAK_CHARS <= m.end() and e0 + TEXT_LEAK_CHARS >= m.start() for s0, e0 in score_spans):
            return True
    return False


def signals_for(
    articles: pd.DataFrame, day: pd.Timestamp, team_match_days: list[pd.Timestamp],
    events: list[pd.Timestamp] | None = None, *, cutoff: pd.Timestamp | None = None,
    window_days: tuple[int, int] = (0, LOOKBACK_DAYS),
) -> dict[str, float]:
    """The five signals for one team before a match on `day`.

    `cutoff`: the moment articles must precede (kick-off; the start of `day` when not given).
    `window_days`: (near, far): articles published from `far` to `near` days before the cutoff;
    the default (0, 7) is the week before the match. (8, 14) is the leak canary: the same signals
    from the week before that, which cannot know anything about this match.

    `articles`: annotated articles of ONE club (see `annotate`), sorted by date.
    `team_match_days`: the dates of that club's matches (any order).
    `events`: appointment dates for the club (computed from `articles` when not given). An
    event's date depends only on articles up to that date, so using the full list and keeping
    events before `day` is the same as using only earlier articles.
    """
    cutoff = day if cutoff is None else cutoff
    near, far = window_days
    dates = articles["date"].to_numpy()
    lo = np.searchsorted(dates, (cutoff - pd.Timedelta(days=far)).to_datetime64(), side="left")
    hi = np.searchsorted(dates, (cutoff - pd.Timedelta(days=near)).to_datetime64(), side="left")  # strictly before
    window = articles.iloc[lo:hi]
    n = len(window)
    out = {sig: float(window[sig].sum()) / (n + PRIOR_ARTICLES) for sig in ("manager_pressure", "squad_unrest", "injury_crisis")}
    out["overall_tone"] = float(window["tone"].sum()) / (n + PRIOR_ARTICLES) if n else 0.0
    events = appointment_events(articles) if events is None else events
    earlier = [e for e in events if e < cutoff - pd.Timedelta(days=near)]
    since = sum(1 for d in team_match_days if earlier[-1] <= d < day) if earlier else 0
    out["new_manager"] = float(bool(earlier) and since < NEW_MANAGER_MATCHES)
    out["n_articles"] = float(n)
    lo30 = np.searchsorted(dates, (cutoff - pd.Timedelta(days=30 + near)).to_datetime64(), side="left")
    out["n_30"] = float(hi - lo30)  # any coverage in the last month (a quiet week is not a data gap)
    return out


def signals_table(
    matches: pd.DataFrame, articles: pd.DataFrame, club_tags: dict[str, str], *,
    names: dict[str, list[str]] | None = None, window_days: tuple[int, int] = (0, LOOKBACK_DAYS),
) -> pd.DataFrame:
    """Signals for both teams of every match, indexed by match_id: news_{signal}_h / _a and news_n_h / _a.

    `matches`: match_id, date, home_team, away_team (canonical names), optionally `kickoff` (naive
    UTC, NaT when unknown), `season`, `home_goals` and `away_goals` (for the text leak filter).
    `articles`: the frame from guardian_api.load_articles. `club_tags`: canonical name -> Guardian
    tag. `names`: canonical name -> spellings (name_variants) used to find the opponent in text.
    The leakage guard is applied (see the module docstring). Clubs without usable articles get
    zeros (the neutral value); `news_n_*` is the number of usable articles in the window.
    `attrs["text_leak_dropped"]` counts, per season, the in-window articles the text filter dropped:
    {"uses": (article, match, team) pairs, "articles": distinct articles}.
    """
    usable = eligible(articles) if len(articles) else articles
    annotated = annotate(usable) if len(usable) else usable
    per_club = {club: annotated[annotated["tag"] == tag].sort_values("date") for club, tag in club_tags.items()} if len(usable) else {}
    days_by_club: dict[str, list[pd.Timestamp]] = {}
    for d, h, a in zip(matches["date"], matches["home_team"], matches["away_team"]):
        days_by_club.setdefault(h, []).append(d)
        days_by_club.setdefault(a, []).append(d)
    n = len(matches)
    kickoffs = matches["kickoff"] if "kickoff" in matches else pd.Series(pd.NaT, index=matches.index)
    seasons = matches["season"] if "season" in matches else pd.Series("all", index=matches.index)
    hgs = matches["home_goals"] if "home_goals" in matches else pd.Series([None] * n, index=matches.index)
    ags = matches["away_goals"] if "away_goals" in matches else pd.Series([None] * n, index=matches.index)
    neutral = {**{s: 0.0 for s in SIGNALS}, "n_articles": 0.0, "n_30": 0.0}
    uses: dict[str, int] = {}
    distinct: dict[str, set[str]] = {}
    near, far = window_days

    def get(club: str, opponent: str, day: pd.Timestamp, kickoff: pd.Timestamp, season: str, hg, ag) -> dict[str, float]:
        frame = per_club.get(club)
        if frame is None or frame.empty:
            return dict(neutral)
        cutoff = kickoff if pd.notna(kickoff) else day  # unknown kick-off: nothing from the match day itself
        before = frame[frame["date"] < cutoff]
        recent = before["date"] >= cutoff - pd.Timedelta(days=max(far, 30 + near))
        opp_names = (names or {}).get(opponent, [opponent])
        leaked = pd.Series(False, index=before.index)
        recent_rows = before[recent.to_numpy()]
        if len(recent_rows):
            leaked.loc[recent_rows.index] = [leaks_result(f"{t}. {tr}", opp_names, hg, ag)
                                             for t, tr in zip(recent_rows["title"], recent_rows["trail"])]
        in_window = (before["date"] >= cutoff - pd.Timedelta(days=far)) & (before["date"] < cutoff - pd.Timedelta(days=near))
        gone = before[leaked & in_window]
        if len(gone):
            uses[season] = uses.get(season, 0) + len(gone)
            distinct.setdefault(season, set()).update(gone["id"])
        clean = before[~leaked]
        return signals_for(clean, day, days_by_club[club], cutoff=cutoff, window_days=window_days) if len(clean) else dict(neutral)

    rows = []
    for mid, d, h, a, k, season, hg, ag in zip(matches["match_id"], matches["date"], matches["home_team"],
                                               matches["away_team"], kickoffs, seasons, hgs, ags):
        sh, sa = get(h, a, d, k, season, hg, ag), get(a, h, d, k, season, hg, ag)
        row = {"match_id": mid}
        for side, sig in (("h", sh), ("a", sa)):
            row.update({f"news_{k_}_{side}": v for k_, v in sig.items() if k_ not in ("n_articles", "n_30")})
            row[f"news_n_{side}"] = sig["n_articles"]
            row[f"news_n30_{side}"] = sig["n_30"]
        rows.append(row)
    table = pd.DataFrame(rows).set_index("match_id")
    table.attrs["text_leak_dropped"] = {s: {"uses": uses[s], "articles": len(distinct[s])} for s in sorted(uses)}
    return table


def latest_signals(articles: pd.DataFrame, club: str, tag: str, match_days: list[pd.Timestamp], now: pd.Timestamp) -> dict[str, float]:
    """The same signals as of `now` (live side): used only if a news feature group is ever promoted."""
    if articles.empty:
        return {**{s: 0.0 for s in SIGNALS}, "n_articles": 0.0, "n_30": 0.0}
    mine = eligible(articles[articles["tag"] == tag])
    mine = annotate(mine).sort_values("date") if len(mine) else mine
    if mine.empty:
        return {**{s: 0.0 for s in SIGNALS}, "n_articles": 0.0, "n_30": 0.0}
    return signals_for(mine, now, match_days, cutoff=now)
