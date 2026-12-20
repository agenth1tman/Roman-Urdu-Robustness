import pytest

from rur.stats import difference_ci, ratio_ci


def test_mean_of_identical_values_has_zero_width():
    ci = ratio_ci([0.5] * 10)
    assert ci.estimate == ci.low == ci.high == 0.5


def test_interval_surrounds_the_estimate():
    ci = ratio_ci([0, 1, 1, 0, 1, 1, 1, 0, 1, 1])
    assert ci.estimate == pytest.approx(0.7)
    assert ci.low < ci.estimate < ci.high
    assert 0 <= ci.low and ci.high <= 1


def test_ratio_is_total_over_total_not_mean_of_ratios():
    # 1 of 1 and 0 of 3: one in four overall, not the average of 100% and 0%
    assert ratio_ci([1, 0], [1, 3]).estimate == pytest.approx(0.25)


def test_same_seed_gives_same_interval():
    values = [0.1, 0.4, 0.35, 0.8, 0.2, 0.6]
    assert ratio_ci(values, seed=3) == ratio_ci(values, seed=3)


def test_more_sentences_give_a_narrower_interval():
    few = ratio_ci([0, 1] * 5)
    many = ratio_ci([0, 1] * 50)
    assert (many.high - many.low) < (few.high - few.low)


def test_difference_of_a_model_with_itself_is_exactly_zero():
    num, den = [1, 2, 0, 3], [3, 3, 3, 3]
    ci = difference_ci(num, den, num, den)
    assert ci.estimate == ci.low == ci.high == 0


def test_clear_difference_excludes_zero():
    ones = [1] * 10
    better = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0]
    worse = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    ci = difference_ci(better, ones, worse, ones)
    assert ci.low > 0


def test_needs_two_sentences():
    with pytest.raises(ValueError):
        ratio_ci([1.0])
