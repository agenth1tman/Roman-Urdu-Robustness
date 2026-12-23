"""Bootstrap confidence intervals, resampling sentences.

Every headline number in this project has the same shape: something counted
per sentence (the numerator) divided by something else counted per sentence
(the denominator), added up over all sentences.

    tokens per word   = total tokens          / total words
    retrieval accuracy = correct retrievals   / retrievals tried
    flip rate         = writer pairs that flip / writer pairs

So one function, `ratio_ci`, covers all of them. A plain average is the
special case where every denominator is 1.

The bootstrap: we only have ~36 sentences, and a different 36 would give a
different number. To see how different, we draw 36 sentences from our own 36
*with replacement* (some appear twice, some not at all), recompute the number,
and repeat thousands of times. The middle 95% of those numbers is the interval.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rur import SEED

N_BOOT = 10_000


@dataclass(frozen=True)
class Interval:
    estimate: float  # the number computed on the real data
    low: float  # lower end of the 95% interval
    high: float  # upper end


def _as_arrays(num, den) -> tuple[np.ndarray, np.ndarray]:
    num = np.asarray(num, dtype=float)
    den = np.ones_like(num) if den is None else np.asarray(den, dtype=float)
    if num.shape != den.shape or num.ndim != 1:
        raise ValueError("numerator and denominator need one value per sentence")
    if len(num) < 2:
        raise ValueError("need at least 2 sentences to bootstrap")
    return num, den


def _resample_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """n_boot rows, each a random choice of n sentence positions with replacement."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _ratios(num: np.ndarray, den: np.ndarray, idx: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return num[idx].sum(axis=1) / den[idx].sum(axis=1)


def _interval(estimate: float, boots: np.ndarray, level: float) -> Interval:
    tail = (1 - level) / 2 * 100
    low, high = np.nanpercentile(boots, [tail, 100 - tail])
    return Interval(float(estimate), float(low), float(high))


def ratio_ci(num, den=None, n_boot: int = N_BOOT, seed: int = SEED, level: float = 0.95) -> Interval:
    """sum(num) / sum(den) with a bootstrap interval. Leave `den` out for a plain mean."""
    num, den = _as_arrays(num, den)
    idx = _resample_indices(len(num), n_boot, seed)
    return _interval(num.sum() / den.sum(), _ratios(num, den, idx), level)


def difference_ci(
    num_a, den_a, num_b, den_b, n_boot: int = N_BOOT, seed: int = SEED, level: float = 0.95
) -> Interval:
    """Interval for (ratio A - ratio B), e.g. model A against model B.

    Both ratios are recomputed on the *same* resampled sentences each time, so
    a sentence that is hard for both models does not blur the comparison.
    If the interval excludes 0, the two are distinguishable on this data.
    """
    num_a, den_a = _as_arrays(num_a, den_a)
    num_b, den_b = _as_arrays(num_b, den_b)
    if len(num_a) != len(num_b):
        raise ValueError("A and B must cover the same sentences")
    idx = _resample_indices(len(num_a), n_boot, seed)
    estimate = num_a.sum() / den_a.sum() - num_b.sum() / den_b.sum()
    return _interval(estimate, _ratios(num_a, den_a, idx) - _ratios(num_b, den_b, idx), level)
