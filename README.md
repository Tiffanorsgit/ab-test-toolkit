# A/B Test Toolkit

Most marketing A/B tests are called too early, on broken traffic splits, by someone reading "p < 0.05" as "B is better". This toolkit covers the full test lifecycle with one rule: **no verdict until the test is valid.**

```
plan     ─► visitors per variant for the lift you care about ─► run length in whole weeks
check    ─► sample ratio mismatch (chi-square): is the 50/50 split really 50/50?
analyse  ─► z-test + 95% CI of the difference + Bayesian P(B better) and expected loss
decide   ─► STOP (broken split) · KEEP RUNNING (under planned size) · SHIP B · KEEP A · NO CLEAR WINNER
revenue  ─► revenue per visitor: Welch t-test + bootstrap CI (revenue is too skewed for plain t-tests)
```

## Use

```bash
pip install -r requirements.txt

python -m abtest plan --baseline 0.03 --mde 0.15 --daily 4000
# 24,193 visitors per variant to detect 3.00% -> 3.45% (+15%) with 80% power at 5% significance
# at 4,000 visitors/day: run for 14 days (whole weeks)

python -m abtest analyse --a 312 10000 --b 368 10050 --planned 24193
# KEEP RUNNING: 10,000 of 24,193 planned visitors per variant. Stopping now inflates false positives.

python -m abtest analyse --a 312 10000 --b 368 10050
# A 3.12%   B 3.66%   lift +17.4%   95% CI of difference [+0.04%, +1.04%]   p=0.0341
# Bayesian: P(B better) 98.2%, expected loss if you ship B 0.002%
# SHIP B: +17.4% relative, 98.2% chance B is better.

python -m abtest analyse --a 312 10000 --b 368 10950
# traffic split check: A got 47.7% (p=5.26e-11)
# STOP: traffic split is broken (sample ratio mismatch). Fix tracking/assignment before reading results.

python -m abtest revenue visitors.csv      # columns: variant, revenue (0 for non-buyers)
python -m pytest -q
```

## What the checks protect against

| Mistake | What the toolkit does |
|---|---|
| Peeking and stopping on a good day | `--planned` holds the verdict at KEEP RUNNING until the planned sample is reached |
| Bot traffic, redirects or caching skewing the split | SRM check overrides every other verdict |
| "Significant" with a tiny, uncertain lift | Reports the confidence interval and expected loss, not only the p-value |
| Partial-week tests (weekend buyers differ) | Run length rounded up to whole weeks |
| t-test on revenue with a few huge orders | Bootstrap CI alongside Welch's t-test |

The tests include a simulation of 600 A/A tests, which confirms the false positive rate stays close to the 5% it promises.
