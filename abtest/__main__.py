"""CLI.
  python -m abtest plan --baseline 0.03 --mde 0.1 --daily 4000
  python -m abtest analyse --a 312 10000 --b 368 10050 [--planned 9000]
  python -m abtest revenue visitors.csv  (columns: variant, revenue)
"""
import argparse
import sys

import pandas as pd

from .stats import analyse, analyse_revenue, days_needed, sample_size


def main(argv=None):
    p = argparse.ArgumentParser(prog="abtest", description="A/B test planning and analysis")
    sub = p.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--baseline", type=float, required=True, help="current conversion rate, e.g. 0.03")
    pl.add_argument("--mde", type=float, required=True, help="smallest relative lift worth detecting, e.g. 0.1")
    pl.add_argument("--daily", type=int, help="visitors per day entering the test")
    pl.add_argument("--power", type=float, default=0.8)
    an = sub.add_parser("analyse")
    an.add_argument("--a", nargs=2, type=int, required=True, metavar=("CONV", "VISITORS"))
    an.add_argument("--b", nargs=2, type=int, required=True, metavar=("CONV", "VISITORS"))
    an.add_argument("--planned", type=int, help="planned visitors per variant")
    rv = sub.add_parser("revenue")
    rv.add_argument("csv")
    a = p.parse_args(argv)
    if a.cmd == "plan":
        n = sample_size(a.baseline, a.mde, power=a.power)
        print(f"{n:,} visitors per variant to detect {a.baseline:.2%} -> {a.baseline * (1 + a.mde):.2%} "
              f"({a.mde:+.0%}) with {a.power:.0%} power at 5% significance")
        if a.daily:
            print(f"at {a.daily:,} visitors/day: run for {days_needed(n, a.daily)} days (whole weeks)")
        return 0
    if a.cmd == "analyse":
        r = analyse(*a.a, *a.b, planned_n=a.planned)
        print(f"A {r.rate_a:.2%}   B {r.rate_b:.2%}   lift {r.rel_lift:+.1%}   "
              f"95% CI of difference [{r.ci_low:+.2%}, {r.ci_high:+.2%}]   p={r.p_value:.4f}")
        print(f"Bayesian: P(B better) {r.prob_b_better:.1%}, expected loss if you ship B {r.expected_loss_choosing_b:.3%}")
        print(f"traffic split check: A got {r.srm['observed_share_a']:.1%} (p={r.srm['p_value']:.3g})")
        print(f"\n{r.verdict}")
        return 0
    df = pd.read_csv(a.csv)
    groups = sorted(df["variant"].unique())
    if len(groups) != 2:
        raise SystemExit("revenue file needs exactly two variants")
    res = analyse_revenue(df.loc[df.variant == groups[0], "revenue"], df.loc[df.variant == groups[1], "revenue"])
    print(f"revenue/visitor {groups[0]} {res['rpv_a']:.2f} vs {groups[1]} {res['rpv_b']:.2f}: "
          f"diff {res['diff']:+.2f}, 95% bootstrap CI [{res['ci_low']:+.2f}, {res['ci_high']:+.2f}], p={res['p_value']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
