"""Paper bets: hypothetical 1-unit bets recorded at prediction time and settled after the match.

Nothing here talks to a bookmaker. A bet is recorded wherever model probability x the best
pre-match price we hold is above 1.02, once per (match, model, market, selection): a later
refresh never adds or changes a bet. After the match the bet gets its result, profit and closing
line value, using the best closing price in the football-data.co.uk CSV (same "best price"
basis as the price taken, so the comparison is like for like).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, aliased

from app.controllers import fixture_controller, market_controller
from app.controllers import prediction_controller as pc
from app.ml import paper_betting as pbt
from app.models import Match, Odds, PaperBet, Team

MODELS = (pc.LIVE_MODEL_NAME, pc.CHALLENGER_MODEL_NAME)
MODEL_LABELS = {pc.LIVE_MODEL_NAME: "Live model (dc_live)", pc.CHALLENGER_MODEL_NAME: "Challenger (dc_sot_live)"}
RULE_TEXT = (f"1 unit on every 1X2 and over/under 2.5 selection where model probability x best pre-match "
             f"odds is above {pbt.VALUE_THRESHOLD}. Hypothetical only: nothing is placed anywhere.")
# index of the price column for each selection
PRICE_INDEX = {("1x2", "home"): 0, ("1x2", "draw"): 1, ("1x2", "away"): 2, ("ou25", "over"): 0, ("ou25", "under"): 1}


@dataclass
class RecordReport:
    fixtures: int = 0
    bets_new: int = 0
    bets_existing: int = 0
    no_odds: int = 0


def best_price(prices: dict[str, tuple[float, ...]] | None, market: str, selection: str) -> tuple[float, str] | None:
    """The highest price across the bookmakers held, and which one; None when there is none."""
    idx = PRICE_INDEX[(market, selection)]
    options = [(p[idx], book) for book, p in (prices or {}).items() if len(p) > idx]
    return max(options) if options else None


def record_bets(db: Session, days: int | None = None, now: datetime | None = None) -> RecordReport:
    """Record a paper bet for each value selection of every upcoming fixture, for both models. Commits.

    Uses each model's last prediction made before kick-off and the best pre-match price held now.
    Existing bets are left exactly as they were.
    """
    now = pc._utc(now or datetime.now(timezone.utc))
    fixtures = fixture_controller.upcoming_fixtures(db, days or 14, now)
    report = RecordReport(fixtures=len(fixtures))
    ids = [f.id for f in fixtures]
    prices = market_controller.pre_prices(db, ids)
    matches = {m.id: m for m in db.scalars(select(Match).where(Match.id.in_(ids)))} if ids else {}
    for model in MODELS:
        preds = pc._live_predictions(db, ids, model)
        for fx in fixtures:
            pred = pc._last_before_kickoff(preds.get(fx.id, []), matches[fx.id])
            if pred is None:
                continue
            probs = market_controller.model_probs(np.asarray(pred.score_grid, dtype=float))
            held = prices.get(fx.id, {})
            if not held:
                report.no_odds += 1
                continue
            for (market, selection) in PRICE_INDEX:
                best = best_price(held.get(market), market, selection)
                if best is None:
                    continue
                odds, book = best
                prob = probs[market][selection]
                if not pbt.is_value_bet(prob, odds):
                    continue
                stmt = insert(PaperBet).values(
                    match_id=fx.id, prediction_id=pred.id, model_name=model, market=market, selection=selection,
                    model_prob=prob, odds_taken=odds, odds_bookmaker=book, placed_at=now, status="open",
                ).on_conflict_do_nothing(constraint="uq_paper_bet").returning(PaperBet.id)
                if db.execute(stmt).first() is None:
                    report.bets_existing += 1
                else:
                    report.bets_new += 1
    db.commit()
    return report


def _won(market: str, selection: str, home_goals: int, away_goals: int) -> bool:
    if market == "1x2":
        outcome = "home" if home_goals > away_goals else "away" if home_goals < away_goals else "draw"
        return selection == outcome
    return (home_goals + away_goals > 2) == (selection == "over")


def _closing_best(db: Session, match_ids: list[int]) -> dict[int, dict[str, dict[str, tuple[float, ...]]]]:
    out: dict[int, dict[str, dict[str, tuple[float, ...]]]] = {}
    if not match_ids:
        return out
    stmt = select(Odds).where(Odds.match_id.in_(match_ids), Odds.timing == "closing", Odds.market.in_(("1x2", "ou25")))
    for o in db.scalars(stmt):
        prices = (o.price_1, o.price_x, o.price_2) if o.market == "1x2" else (o.price_1, o.price_2)
        if all(p is not None for p in prices):
            out.setdefault(o.match_id, {}).setdefault(o.market, {})[o.bookmaker] = tuple(float(p) for p in prices)
    return out


def settle_bets(db: Session, now: datetime | None = None) -> dict[str, int]:
    """Settle bets whose match has finished (result, profit) and fill closing line value where the CSV has it. Commits.

    A bet settled before its closing price was available gets its CLV on a later run.
    """
    now = pc._utc(now or datetime.now(timezone.utc))
    stmt = (select(PaperBet, Match).join(Match, Match.id == PaperBet.match_id)
            .where(Match.status == "finished", Match.home_goals.is_not(None), Match.away_goals.is_not(None),
                   or_(PaperBet.status == "open", PaperBet.clv.is_(None))))
    rows = db.execute(stmt).all()
    closing = _closing_best(db, [b.match_id for b, _ in rows])
    counts = {"settled": 0, "clv_filled": 0}
    for bet, match in rows:
        if bet.status == "open":
            won = _won(bet.market, bet.selection, match.home_goals, match.away_goals)
            bet.won, bet.profit, bet.status, bet.settled_at = won, pbt.profit(won, float(bet.odds_taken)), "settled", now
            counts["settled"] += 1
        best = best_price(closing.get(bet.match_id, {}).get(bet.market), bet.market, bet.selection)
        if best is not None and bet.clv is None:
            bet.closing_odds = best[0]
            bet.clv = pbt.closing_line_value(float(bet.odds_taken), best[0])
            counts["clv_filled"] += 1
    db.commit()
    return counts


def _bet_out(bet: PaperBet, match: Match, home: Team, away: Team) -> dict[str, Any]:
    return {"id": bet.id, "match_id": bet.match_id, "date": match.date.isoformat(), "home_team": home.name,
            "away_team": away.name, "model": bet.model_name, "market": bet.market, "selection": bet.selection,
            "model_prob": bet.model_prob, "odds_taken": float(bet.odds_taken), "odds_bookmaker": bet.odds_bookmaker,
            "placed_at": bet.placed_at, "status": bet.status, "won": bet.won, "profit": bet.profit,
            "closing_odds": float(bet.closing_odds) if bet.closing_odds is not None else None, "clv": bet.clv}


def overview(db: Session, limit: int = 200) -> dict[str, Any]:
    """Running profit, ROI, average CLV with its standard error, bet counts and the verdict, per model."""
    h, a = aliased(Team), aliased(Team)
    rows = db.execute(select(PaperBet, Match, h, a).join(Match, Match.id == PaperBet.match_id)
                      .join(h, h.id == Match.home_team_id).join(a, a.id == Match.away_team_id)
                      .order_by(Match.date, Match.id, PaperBet.id)).all()
    summaries = []
    for model in MODELS:
        mine = [b for b, *_ in rows if b.model_name == model]
        settled = [b for b in mine if b.status == "settled"]
        s = pbt.summarise([b.profit for b in settled], [b.clv for b in settled if b.clv is not None],
                          n_open=len(mine) - len(settled))
        running, series = 0.0, []
        for b in settled:
            running += b.profit
            series.append(round(running, 4))
        summaries.append({"model": model, "label": MODEL_LABELS[model], "bets": s.bets, "settled": s.settled,
                          "open": s.open, "profit": s.profit, "roi": s.roi, "avg_clv": s.avg_clv, "clv_se": s.clv_se,
                          "clv_bets": s.clv_bets, "verdict": s.verdict, "profit_series": series})
    newest = sorted(rows, key=lambda r: (r[1].date, r[1].id, r[0].id), reverse=True)[:limit]
    return {"rule": RULE_TEXT, "summaries": summaries, "bets": [_bet_out(*r[:2], r[2], r[3]) for r in newest]}
