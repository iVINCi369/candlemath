"""Reference values, invariants and definitional properties."""
import math
import unittest

import candlemath as cm
from tests.data import (WILDER_CLOSES, WILDER_RSI_14, HIGHS, LOWS, trending)

# The published Wilder table was computed by hand with values rounded to two
# decimals at every step of the recurrence. That rounding introduces a small
# systematic offset which decays as the recursion washes out the seed: ~0.07 at
# the first value, ~0.02 by the last. Our values are the unrounded ones, and
# they are checked to 1e-10 against an independent implementation in
# test_crosscheck.py. This tolerance covers the table's own error, not ours.
TABLE_TOLERANCE = 0.08


class TestLengthInvariant(unittest.TestCase):
    """Every series comes back the same length as the input, with None where
    the indicator is not yet defined. Everything else in the library relies on
    this — it is what makes zipping two series together safe."""

    def test_all_series_match_input_length(self):
        n = len(WILDER_CLOSES)
        cases = {
            "sma": cm.sma(WILDER_CLOSES, 5),
            "ema": cm.ema(WILDER_CLOSES, 5),
            "rma": cm.rma(WILDER_CLOSES, 5),
            "stdev": cm.stdev(WILDER_CLOSES, 5),
            "rsi": cm.rsi(WILDER_CLOSES, 14),
            "atr": cm.atr(HIGHS, LOWS, WILDER_CLOSES, 14),
            "true_range": cm.true_range(HIGHS, LOWS, WILDER_CLOSES),
        }
        for name, series in cases.items():
            self.assertEqual(len(series), n, f"{name} changed the length")

    def test_macd_and_bollinger_lengths(self):
        n = len(WILDER_CLOSES)
        for series in cm.macd(WILDER_CLOSES) + cm.bollinger(WILDER_CLOSES, 10):
            self.assertEqual(len(series), n)

    def test_adx_lengths(self):
        h, l, c = trending()
        for series in cm.adx(h, l, c, 14):
            self.assertEqual(len(series), len(c))

    def test_too_short_input_is_all_none(self):
        self.assertTrue(all(v is None for v in cm.ema([1.0, 2.0], 14)))
        self.assertTrue(all(v is None for v in cm.rsi([1.0, 2.0, 3.0], 14)))
        self.assertTrue(all(v is None for v in cm.sma([], 5)))


class TestRSI(unittest.TestCase):
    def test_matches_published_table(self):
        got = cm.rsi(WILDER_CLOSES, 14)
        for offset, expected in enumerate(WILDER_RSI_14):
            i = 14 + offset
            self.assertAlmostEqual(
                got[i], expected, delta=TABLE_TOLERANCE,
                msg=f"RSI[{i}]: table says {expected}, we produce {got[i]}")

    def test_error_against_table_decays(self):
        """The gap to the published table shrinks along the series. If it grew
        instead, the disagreement would be ours, not the table's rounding."""
        got = cm.rsi(WILDER_CLOSES, 14)
        first = abs(got[14] - WILDER_RSI_14[0])
        last = abs(got[32] - WILDER_RSI_14[-1])
        self.assertLess(last, first)

    def test_first_defined_index(self):
        got = cm.rsi(WILDER_CLOSES, 14)
        self.assertIsNone(got[13])
        self.assertIsNotNone(got[14])

    def test_bounded_0_to_100(self):
        for series in ([float(i) for i in range(60)],
                       [float(60 - i) for i in range(60)],
                       WILDER_CLOSES):
            for v in cm.rsi(series, 14):
                if v is not None:
                    self.assertGreaterEqual(v, 0.0)
                    self.assertLessEqual(v, 100.0)

    def test_monotone_rise_saturates_at_100(self):
        got = cm.rsi([float(i) for i in range(40)], 14)
        self.assertAlmostEqual(got[-1], 100.0, delta=1e-9)

    def test_monotone_fall_saturates_at_0(self):
        got = cm.rsi([float(40 - i) for i in range(40)], 14)
        self.assertAlmostEqual(got[-1], 0.0, delta=1e-9)


class TestMovingAverages(unittest.TestCase):
    def test_ema_seed_is_sma(self):
        got = cm.ema(WILDER_CLOSES, 10)
        self.assertAlmostEqual(got[9], sum(WILDER_CLOSES[:10]) / 10, places=12)

    def test_ema_follows_its_recurrence(self):
        p = 10
        k = 2 / (p + 1)
        got = cm.ema(WILDER_CLOSES, p)
        for i in range(p, len(WILDER_CLOSES)):
            expected = WILDER_CLOSES[i] * k + got[i - 1] * (1 - k)
            self.assertAlmostEqual(got[i], expected, places=12)

    def test_rma_follows_its_recurrence(self):
        p = 10
        got = cm.rma(WILDER_CLOSES, p)
        for i in range(p, len(WILDER_CLOSES)):
            expected = (got[i - 1] * (p - 1) + WILDER_CLOSES[i]) / p
            self.assertAlmostEqual(got[i], expected, places=12)

    def test_rma_is_not_ema(self):
        """Guard against the classic substitution. If someone "simplifies" rma
        into a call to ema, this fails."""
        a = cm.rma(WILDER_CLOSES, 14)
        b = cm.ema(WILDER_CLOSES, 14)
        self.assertGreater(abs(a[-1] - b[-1]), 0.01)

    def test_constant_input_is_constant_output(self):
        for fn in (cm.sma, cm.ema, cm.rma):
            for v in fn([7.0] * 50, 14):
                if v is not None:
                    self.assertAlmostEqual(v, 7.0, places=12)

    def test_sma_equals_direct_mean(self):
        got = cm.sma(WILDER_CLOSES, 7)
        for i in range(6, len(WILDER_CLOSES)):
            window = WILDER_CLOSES[i - 6:i + 1]
            self.assertAlmostEqual(got[i], sum(window) / 7, places=12)


class TestTrueRangeAndATR(unittest.TestCase):
    def test_gap_uses_previous_close(self):
        """A bar that gaps away from the previous close has a true range wider
        than its own high-low. This is the whole point of the measure."""
        highs = [10.0, 12.0]
        lows = [9.0, 11.5]
        closes = [9.5, 11.8]
        tr = cm.true_range(highs, lows, closes)
        self.assertAlmostEqual(tr[1], 2.5, places=12)   # 12.0 - 9.5
        self.assertGreater(tr[1], highs[1] - lows[1])

    def test_first_bar_falls_back_to_range(self):
        tr = cm.true_range([10.0], [9.0], [9.5])
        self.assertAlmostEqual(tr[0], 1.0, places=12)

    def test_atr_is_positive(self):
        for v in cm.atr(HIGHS, LOWS, WILDER_CLOSES, 14):
            if v is not None:
                self.assertGreater(v, 0.0)


class TestADX(unittest.TestCase):
    def test_strong_uptrend_reads_high(self):
        a, dip, dim = cm.adx(*trending(direction=1), 14)
        self.assertGreater(a[-1], 40, "a clean trend must register on ADX")
        self.assertGreater(dip[-1], dim[-1], "+DI must lead in an uptrend")

    def test_downtrend_flips_the_di_pair(self):
        _, dip, dim = cm.adx(*trending(direction=-1), 14)
        self.assertGreater(dim[-1], dip[-1])

    def test_bounded_0_to_100(self):
        for series in cm.adx(*trending(), 14):
            for v in series:
                if v is not None:
                    self.assertGreaterEqual(v, 0.0)
                    self.assertLessEqual(v, 100.0 + 1e-9)

    def test_short_input_is_all_none(self):
        h, l, c = trending(n=10)
        for series in cm.adx(h, l, c, 14):
            self.assertTrue(all(v is None for v in series))


class TestBollinger(unittest.TestCase):
    def test_bands_straddle_the_middle(self):
        up, mid, lo = cm.bollinger(WILDER_CLOSES, 10, 2.0)
        for u, m, l in zip(up, mid, lo):
            if None in (u, m, l):
                continue
            self.assertGreaterEqual(u, m)
            self.assertGreaterEqual(m, l)

    def test_zero_volatility_collapses_the_bands(self):
        up, mid, lo = cm.bollinger([5.0] * 40, 20, 2.0)
        self.assertAlmostEqual(up[-1], lo[-1], places=12)


class TestMACD(unittest.TestCase):
    def test_histogram_is_line_minus_signal(self):
        line, sig, hist = cm.macd(WILDER_CLOSES, 3, 6, 3)
        for a, b, h in zip(line, sig, hist):
            if None in (a, b, h):
                continue
            self.assertAlmostEqual(h, a - b, places=12)


class TestSwingsAndLevels(unittest.TestCase):
    def test_pivots_never_touch_the_last_bars(self):
        right = 3
        hi, lo = cm.swing_points(HIGHS, LOWS, 3, right)
        limit = len(HIGHS) - right
        for i, _ in hi + lo:
            self.assertLess(i, limit)

    def test_pivot_is_the_extreme_of_its_window(self):
        hi, lo = cm.swing_points(HIGHS, LOWS, 2, 2)
        for i, price in hi:
            self.assertEqual(price, max(HIGHS[i - 2:i + 3]))
        for i, price in lo:
            self.assertEqual(price, min(LOWS[i - 2:i + 3]))

    def test_clustering_merges_nearby_points(self):
        pts = [(1, 100.0), (5, 100.3), (9, 100.2), (20, 120.0)]
        levels = cm.cluster_levels(pts, tolerance_pct=0.6)
        self.assertEqual(len(levels), 2)
        biggest = max(levels, key=lambda x: x["touches"])
        self.assertEqual(biggest["touches"], 3)
        self.assertAlmostEqual(biggest["price"], 100.1667, places=3)

    def test_clustering_handles_empty_input(self):
        self.assertEqual(cm.cluster_levels([]), [])


if __name__ == "__main__":
    unittest.main()
