import math

import pytest

from app.ml import paper_betting as pb


def test_value_rule_is_strictly_above_1_02() -> None:
    assert pb.is_value_bet(0.50, 2.10)  # 1.05
    assert not pb.is_value_bet(0.50, 2.04)  # exactly 1.02 is not enough
    assert not pb.is_value_bet(0.40, 2.20)  # 0.88
    assert pb.edge(0.25, 4.0) == 1.0


def test_profit_and_clv() -> None:
    assert pb.profit(True, 2.5) == 1.5 and pb.profit(False, 2.5) == -1.0
    assert pb.closing_line_value(2.20, 2.00) == pytest.approx(0.10)
    assert pb.closing_line_value(1.90, 2.00) == pytest.approx(-0.05)
    with pytest.raises(ValueError):
        pb.closing_line_value(2.0, 1.0)


def test_mean_and_standard_error() -> None:
    assert pb.mean_and_se([]) == (None, None)
    assert pb.mean_and_se([0.1]) == (0.1, None)
    mean, se = pb.mean_and_se([0.0, 0.2, 0.4])
    assert mean == pytest.approx(0.2) and se == pytest.approx(0.2 / math.sqrt(3))


def test_verdict_needs_200_bets_and_more_than_2_se() -> None:
    assert pb.verdict(199, 0.05, 0.001) == pb.TOO_EARLY
    assert pb.verdict(0, None, None) == pb.TOO_EARLY
    assert pb.verdict(200, 0.05, 0.02) == pb.BEATING  # 2.5 SE
    assert pb.verdict(200, 0.04, 0.02) == pb.NOT_BEATING  # exactly 2 SE is not more than 2 SE
    assert pb.verdict(500, -0.03, 0.001) == pb.NOT_BEATING  # significantly negative
    assert pb.verdict(300, None, None) == pb.NOT_BEATING


def test_summarise() -> None:
    s = pb.summarise([1.5, -1.0, -1.0], [0.05, -0.02, 0.03], n_open=4)
    assert (s.bets, s.settled, s.open, s.clv_bets) == (7, 3, 4, 3)
    assert s.profit == pytest.approx(-0.5) and s.roi == pytest.approx(-0.5 / 3)
    assert s.avg_clv == pytest.approx(0.02) and s.verdict == pb.TOO_EARLY
    empty = pb.summarise([], [], 0)
    assert empty.roi is None and empty.avg_clv is None and empty.bets == 0
