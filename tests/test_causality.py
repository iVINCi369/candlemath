"""The no-lookahead guarantee, checked directly.

An indicator is causal when its value at bar ``i`` depends only on bars up to
``i``. The consequence you care about: appending new bars must never change a
value that was already computed.

That is exactly what these tests assert. Each indicator is computed over the
full series and over a truncated prefix, and every overlapping position must
agree to within floating-point noise. An implementation that centres a window,
peeks at the next bar, or normalises by a full-series maximum fails here.
"""
import unittest

import candlemath as cm
from tests.data import WILDER_CLOSES, HIGHS, LOWS, trending

CUT = 25


class TestCausality(unittest.TestCase):

    def _assert_prefix_stable(self, full, part, label):
        for i in range(len(part)):
            a, b = full[i], part[i]
            if a is None or b is None:
                self.assertEqual(
                    a, b, f"{label}: definedness differs at bar {i}")
            else:
                self.assertAlmostEqual(
                    a, b, places=10,
                    msg=f"{label}: bar {i} changed when later bars arrived "
                        f"({b} -> {a}) — the indicator is looking ahead")

    def test_moving_averages(self):
        for name, fn in (("sma", cm.sma), ("ema", cm.ema), ("rma", cm.rma)):
            self._assert_prefix_stable(
                fn(WILDER_CLOSES, 10), fn(WILDER_CLOSES[:CUT], 10), name)

    def test_stdev(self):
        self._assert_prefix_stable(
            cm.stdev(WILDER_CLOSES, 10), cm.stdev(WILDER_CLOSES[:CUT], 10),
            "stdev")

    def test_rsi(self):
        self._assert_prefix_stable(
            cm.rsi(WILDER_CLOSES, 14), cm.rsi(WILDER_CLOSES[:CUT], 14), "rsi")

    def test_true_range_and_atr(self):
        self._assert_prefix_stable(
            cm.true_range(HIGHS, LOWS, WILDER_CLOSES),
            cm.true_range(HIGHS[:CUT], LOWS[:CUT], WILDER_CLOSES[:CUT]),
            "true_range")
        self._assert_prefix_stable(
            cm.atr(HIGHS, LOWS, WILDER_CLOSES, 14),
            cm.atr(HIGHS[:CUT], LOWS[:CUT], WILDER_CLOSES[:CUT], 14), "atr")

    def test_macd(self):
        full = cm.macd(WILDER_CLOSES, 3, 6, 3)
        part = cm.macd(WILDER_CLOSES[:CUT], 3, 6, 3)
        for name, f, p in zip(("macd_line", "signal", "hist"), full, part):
            self._assert_prefix_stable(f, p, name)

    def test_bollinger(self):
        full = cm.bollinger(WILDER_CLOSES, 10, 2.0)
        part = cm.bollinger(WILDER_CLOSES[:CUT], 10, 2.0)
        for name, f, p in zip(("upper", "middle", "lower"), full, part):
            self._assert_prefix_stable(f, p, name)

    def test_adx(self):
        h, l, c = trending(n=120)
        cut = 90
        full = cm.adx(h, l, c, 14)
        part = cm.adx(h[:cut], l[:cut], c[:cut], 14)
        for name, f, p in zip(("adx", "di_plus", "di_minus"), full, part):
            self._assert_prefix_stable(f, p, name)

    def test_bar_by_bar_replay_matches_batch(self):
        """The strongest form of the property: feed the series one bar at a
        time, as a live system would, and the last value of each incremental
        run must equal the batch value at that bar."""
        batch = cm.rsi(WILDER_CLOSES, 14)
        for n in range(15, len(WILDER_CLOSES) + 1):
            live = cm.rsi(WILDER_CLOSES[:n], 14)
            self.assertAlmostEqual(
                live[-1], batch[n - 1], places=10,
                msg=f"streaming and batch disagree at bar {n - 1}")


class TestPivotConfirmationLag(unittest.TestCase):
    """Swing pivots are the one place where a lag is unavoidable, and the
    library is explicit about it rather than pretending otherwise."""

    def test_confirmed_pivots_never_change(self):
        full_hi, full_lo = cm.swing_points(HIGHS, LOWS, 2, 2)
        part_hi, part_lo = cm.swing_points(HIGHS[:CUT], LOWS[:CUT], 2, 2)
        for p in part_hi:
            self.assertIn(p, full_hi)
        for p in part_lo:
            self.assertIn(p, full_lo)

    def test_last_bars_yield_no_pivot(self):
        right = 3
        hi, lo = cm.swing_points(HIGHS, LOWS, 3, right)
        for i, _ in hi + lo:
            self.assertLess(i, len(HIGHS) - right)


if __name__ == "__main__":
    unittest.main()
