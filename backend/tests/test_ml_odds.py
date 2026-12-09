import pytest

from app.ml.odds import booksum, remove_margin

ODDS_1X2 = [1.5, 4.2, 6.5]
ODDS_2WAY = [1.9, 1.95]


@pytest.mark.parametrize("method", ["basic", "power", "shin"])
@pytest.mark.parametrize("odds", [ODDS_1X2, ODDS_2WAY, [2.7, 2.3, 4.4]])
def test_probabilities_sum_to_one(method: str, odds: list[float]) -> None:
    result = remove_margin(odds, method)
    assert sum(result.probabilities) == pytest.approx(1)
    assert all(0 < p < 1 for p in result.probabilities)
    assert result.margin == pytest.approx(booksum(odds) - 1)
    assert result.method == method


def test_basic_normalisation_by_hand() -> None:
    # 1/1.5 + 1/4.2 + 1/6.5 = 0.66667 + 0.23810 + 0.15385 = 1.05861
    result = remove_margin([2.0, 2.0])
    assert result.probabilities == pytest.approx((0.5, 0.5))
    assert result.margin == pytest.approx(0.0)

    result = remove_margin([1.8, 2.2])  # booksum 0.55556 + 0.45455 = 1.01010
    assert result.probabilities == pytest.approx((0.55556 / 1.0101, 0.45455 / 1.0101), abs=1e-4)
    assert result.margin == pytest.approx(0.0101, abs=1e-4)
    assert result.fair_odds == pytest.approx(tuple(1 / p for p in result.probabilities))


def test_power_and_shin_give_the_favourite_more_than_basic() -> None:
    basic = remove_margin(ODDS_1X2, "basic").probabilities
    for method in ("power", "shin"):
        adjusted = remove_margin(ODDS_1X2, method).probabilities
        assert adjusted[0] > basic[0]  # favourite
        assert adjusted[2] < basic[2]  # longshot
        assert adjusted[0] == pytest.approx(basic[0], abs=0.03)  # but not wildly different


@pytest.mark.parametrize("bad", [[1.0, 2.0], [0.5, 3.0], [float("nan"), 2.0], [2.0], [2.0, -3.0]])
def test_invalid_odds_raise(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        remove_margin(bad)


def test_negative_margin_and_unknown_method_raise() -> None:
    with pytest.raises(ValueError, match="negative margin"):
        remove_margin([2.2, 2.2])  # booksum 0.909
    with pytest.raises(ValueError, match="unknown method"):
        remove_margin(ODDS_1X2, "magic")
