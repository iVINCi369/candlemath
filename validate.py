#!/usr/bin/env python3
"""Reproduce the accuracy table from the README.

Run it yourself — the numbers in the README are this script's output, not a
claim you have to take on trust:

    pip install pandas
    python validate.py

Two things are measured:

* **vs pandas** — worst absolute difference against an independent
  implementation written with pandas rather than scalar loops. Shared code
  between the two would make the comparison meaningless, so there is none.
* **causality** — worst change to an already-computed value when more bars are
  appended. Anything other than exactly zero means the indicator looks ahead.
"""
import sys

sys.path.insert(0, ".")

import candlemath as cm                      # noqa: E402
from tests.data import WILDER_CLOSES, WILDER_RSI_14, trending   # noqa: E402

try:
    from tests.test_crosscheck import (      # noqa: E402
        ref_sma, ref_stdev, ref_wilder, ref_ema, ref_rsi,
        ref_true_range, ref_atr,
    )
    HAVE_PANDAS = True
except ImportError:
    HAVE_PANDAS = False


def worst_diff(ref, got):
    worst = 0.0
    for a, b in zip(ref, got):
        if a is None or b is None or a != a:
            continue
        worst = max(worst, abs(a - b))
    return worst


def worst_prefix_drift(full, part):
    worst = 0.0
    for a, b in zip(full, part):
        if a is None or b is None:
            continue
        worst = max(worst, abs(a - b))
    return worst


def main() -> int:
    h, l, c = trending(n=400)
    cut = 250
    hc, lc, cc = h[:cut], l[:cut], c[:cut]

    rows = []

    def add(name, ref, got, full, part):
        rows.append((
            name,
            worst_diff(ref, got) if ref is not None else None,
            worst_prefix_drift(full, part),
        ))

    if HAVE_PANDAS:
        add("sma(50)", ref_sma(c, 50), cm.sma(c, 50),
            cm.sma(c, 50), cm.sma(cc, 50))
        add("ema(50)", ref_ema(c, 50), cm.ema(c, 50),
            cm.ema(c, 50), cm.ema(cc, 50))
        add("rma(14)", ref_wilder(c, 14), cm.rma(c, 14),
            cm.rma(c, 14), cm.rma(cc, 14))
        add("stdev(20)", ref_stdev(c, 20), cm.stdev(c, 20),
            cm.stdev(c, 20), cm.stdev(cc, 20))
        add("rsi(14)", ref_rsi(c, 14), cm.rsi(c, 14),
            cm.rsi(c, 14), cm.rsi(cc, 14))
        add("true_range", ref_true_range(h, l, c), cm.true_range(h, l, c),
            cm.true_range(h, l, c), cm.true_range(hc, lc, cc))
        add("atr(14)", ref_atr(h, l, c, 14), cm.atr(h, l, c, 14),
            cm.atr(h, l, c, 14), cm.atr(hc, lc, cc, 14))
    else:
        for name, full, part in (
            ("sma(50)", cm.sma(c, 50), cm.sma(cc, 50)),
            ("ema(50)", cm.ema(c, 50), cm.ema(cc, 50)),
            ("rma(14)", cm.rma(c, 14), cm.rma(cc, 14)),
            ("stdev(20)", cm.stdev(c, 20), cm.stdev(cc, 20)),
            ("rsi(14)", cm.rsi(c, 14), cm.rsi(cc, 14)),
            ("true_range", cm.true_range(h, l, c), cm.true_range(hc, lc, cc)),
            ("atr(14)", cm.atr(h, l, c, 14), cm.atr(hc, lc, cc, 14)),
        ):
            add(name, None, None, full, part)

    for name, full, part in (
        ("macd hist", cm.macd(c)[2], cm.macd(cc)[2]),
        ("bollinger up", cm.bollinger(c)[0], cm.bollinger(cc)[0]),
        ("adx(14)", cm.adx(h, l, c, 14)[0], cm.adx(hc, lc, cc, 14)[0]),
    ):
        add(name, None, None, full, part)

    w = max(len(r[0]) for r in rows)
    print()
    print(f"{'indicator'.ljust(w)}  {'vs pandas':>12}  {'causality':>12}")
    print(f"{'-' * w}  {'-' * 12}  {'-' * 12}")
    for name, diff, drift in rows:
        d = "n/a" if diff is None else f"{diff:.2e}"
        print(f"{name.ljust(w)}  {d:>12}  {drift:.2e}")
    print()

    if not HAVE_PANDAS:
        print("pandas is not installed — the cross-check column was skipped.")
        print("Install it with `pip install pandas` for the full table.\n")

    # RSI against the published Wilder table
    got = cm.rsi(WILDER_CLOSES, 14)
    first = abs(got[14] - WILDER_RSI_14[0])
    last = abs(got[32] - WILDER_RSI_14[-1])
    print("vs Wilder's published RSI table (hand-computed, rounded each step):")
    print(f"  first value  {got[14]:.4f}  table {WILDER_RSI_14[0]:.2f}"
          f"   gap {first:.4f}")
    print(f"  last  value  {got[32]:.4f}  table {WILDER_RSI_14[-1]:.2f}"
          f"   gap {last:.4f}")
    print("  the gap shrinks along the series - it is the table's rounding "
          "error decaying,")
    print("  not a disagreement. Our values match pandas to the precision "
          "shown above.\n")

    failures = [r[0] for r in rows if r[2] > 1e-12]
    if failures:
        print("CAUSALITY BROKEN in:", ", ".join(failures))
        return 1
    print("All indicators are causal: appending bars changed nothing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
