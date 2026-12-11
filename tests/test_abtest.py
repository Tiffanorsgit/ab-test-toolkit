import numpy as np
import pytest

from abtest import analyse, analyse_revenue, sample_size, srm_check
from abtest.stats import days_needed


def test_sample_size_matches_reference():
    # 10% -> 12% at alpha .05 power .8 two-sided: ~3,841 per group (standard tables / G*Power)
    assert 3800 <= sample_size(0.10, 0.20) <= 3900


def test_smaller_effects_need_more_traffic():
    assert sample_size(0.03, 0.05) > sample_size(0.03, 0.10) > sample_size(0.03, 0.30)


def test_srm_detects_broken_split():
    assert srm_check(10_000, 10_100)["mismatch"] is False
    assert srm_check(10_000, 11_000)["mismatch"] is True


def test_false_positive_rate_is_about_alpha():
    rng = np.random.default_rng(1)
    n, p = 5000, 0.05
    hits = sum(analyse(rng.binomial(n, p), n, rng.binomial(n, p), n).significant for _ in range(600))
    assert 0.025 < hits / 600 < 0.08


def test_clear_winner_and_verdicts():
    r = analyse(300, 10_000, 400, 10_000)
    assert r.significant and r.prob_b_better > 0.99 and r.verdict.startswith("SHIP B")
    assert r.ci_low > 0
    assert analyse(300, 10_000, 400, 10_000, planned_n=20_000).verdict.startswith("KEEP RUNNING")
    assert analyse(300, 10_000, 305, 10_000).verdict.startswith("NO CLEAR WINNER")
    assert analyse(300, 10_000, 400, 12_000).verdict.startswith("STOP")


def test_revenue_test_on_skewed_data():
    rng = np.random.default_rng(2)
    a = rng.binomial(1, 0.04, 20_000) * rng.lognormal(7, 1, 20_000)
    b = rng.binomial(1, 0.05, 20_000) * rng.lognormal(7, 1, 20_000)
    res = analyse_revenue(a, b, boot=1000)
    assert res["diff"] > 0 and res["ci_low"] < res["diff"] < res["ci_high"]


def test_days_rounded_to_whole_weeks():
    assert days_needed(10_000, 3_000) == 7 and days_needed(20_000, 3_000) == 14


def test_bad_input_rejected():
    with pytest.raises(ValueError):
        analyse(11, 10, 1, 10)
    with pytest.raises(ValueError):
        sample_size(0.9, 0.5)
