"""Statistics for conversion and revenue A/B tests.

Covers the mistakes that sink most marketing tests:
* running without a sample size (stopping early on a lucky day)
* broken traffic splits (sample ratio mismatch) that make every result unreliable
* reading "p < 0.05" as "B is better" with no idea how big or how sure
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats


def sample_size(baseline: float, mde_relative: float, alpha: float = 0.05, power: float = 0.8,
                two_sided: bool = True) -> int:
    """Visitors needed per variant to detect a relative lift of ``mde_relative``."""
    if not 0 < baseline < 1:
        raise ValueError("baseline must be a rate between 0 and 1")
    p1, p2 = baseline, baseline * (1 + mde_relative)
    if not 0 < p2 < 1:
        raise ValueError("baseline × (1 + mde) must stay between 0 and 1")
    za = stats.norm.ppf(1 - alpha / (2 if two_sided else 1))
    zb = stats.norm.ppf(power)
    pbar = (p1 + p2) / 2
    n = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p2 - p1) ** 2
    return math.ceil(n)


def srm_check(n_a: int, n_b: int, expected_share_a: float = 0.5, threshold: float = 0.001) -> dict:
    """Chi-square test that traffic split matches the plan. p below threshold = broken test."""
    total = n_a + n_b
    exp = [total * expected_share_a, total * (1 - expected_share_a)]
    chi2, p = stats.chisquare([n_a, n_b], exp)
    return {"chi2": float(chi2), "p_value": float(p), "mismatch": bool(p < threshold),
            "observed_share_a": n_a / total if total else float("nan")}


@dataclass
class Result:
    rate_a: float
    rate_b: float
    abs_diff: float
    rel_lift: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool
    prob_b_better: float
    expected_loss_choosing_b: float
    srm: dict
    verdict: str

    def as_dict(self):
        return asdict(self)


def bayes(conv_a, n_a, conv_b, n_b, draws: int = 200_000, seed: int = 0) -> tuple[float, float]:
    """P(B > A) and expected loss (in conversion rate) of shipping B, with Beta(1,1) priors."""
    rng = np.random.default_rng(seed)
    a = rng.beta(1 + conv_a, 1 + n_a - conv_a, draws)
    b = rng.beta(1 + conv_b, 1 + n_b - conv_b, draws)
    return float((b > a).mean()), float(np.maximum(a - b, 0).mean())


def analyse(conv_a: int, n_a: int, conv_b: int, n_b: int, alpha: float = 0.05,
            planned_n: int | None = None, expected_share_a: float = 0.5) -> Result:
    if min(n_a, n_b) <= 0 or not (0 <= conv_a <= n_a and 0 <= conv_b <= n_b):
        raise ValueError("conversions must be between 0 and visitors, visitors > 0")
    pa, pb = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se0 = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se0 if se0 else 0.0
    p = float(2 * stats.norm.sf(abs(z)))
    se = math.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    zc = stats.norm.ppf(1 - alpha / 2)
    lo, hi = pb - pa - zc * se, pb - pa + zc * se
    pbb, loss = bayes(conv_a, n_a, conv_b, n_b)
    srm = srm_check(n_a, n_b, expected_share_a)
    sig = p < alpha
    if srm["mismatch"]:
        verdict = "STOP: traffic split is broken (sample ratio mismatch). Fix tracking/assignment before reading results."
    elif planned_n and min(n_a, n_b) < planned_n:
        verdict = (f"KEEP RUNNING: {min(n_a, n_b):,} of {planned_n:,} planned visitors per variant. "
                   "Stopping now inflates false positives.")
    elif sig and pb > pa:
        verdict = f"SHIP B: +{(pb / pa - 1) if pa else float('inf'):.1%} relative, {pbb:.1%} chance B is better."
    elif sig:
        verdict = "KEEP A: B is significantly worse."
    else:
        verdict = (f"NO CLEAR WINNER: the true difference could be anywhere from {lo:+.2%} to {hi:+.2%} "
                   "(absolute). Pick on cost/simplicity or test a bolder change.")
    return Result(pa, pb, pb - pa, (pb / pa - 1) if pa else float("nan"), lo, hi, p, sig, pbb, loss, srm, verdict)


def analyse_revenue(rev_a: np.ndarray, rev_b: np.ndarray, alpha: float = 0.05, boot: int = 5000, seed: int = 0) -> dict:
    """Revenue per visitor: Welch t-test plus a bootstrap CI (revenue is heavily skewed)."""
    rev_a, rev_b = np.asarray(rev_a, float), np.asarray(rev_b, float)
    t, p = stats.ttest_ind(rev_b, rev_a, equal_var=False)
    rng = np.random.default_rng(seed)
    diffs = np.array([rng.choice(rev_b, len(rev_b)).mean() - rng.choice(rev_a, len(rev_a)).mean() for _ in range(boot)])
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"rpv_a": rev_a.mean(), "rpv_b": rev_b.mean(), "diff": rev_b.mean() - rev_a.mean(),
            "ci_low": float(lo), "ci_high": float(hi), "p_value": float(p), "significant": bool(p < alpha)}


def days_needed(n_per_variant: int, daily_visitors: int, variants: int = 2) -> int:
    """Round up to whole weeks so every weekday is covered equally."""
    days = math.ceil(n_per_variant * variants / max(daily_visitors, 1))
    return max(7, math.ceil(days / 7) * 7)
