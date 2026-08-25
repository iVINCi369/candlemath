"""Cross-validation against an independent implementation.

The point of this file is that the reference implementations below are written
in a different style, by different means (vectorised pandas rather than scalar
loops). Agreement between two implementations that share no code is meaningful
evidence of correctness; a test that re-derives the value the same way the
library does would prove nothing.

pandas is a test-only dependency. If it is not installed these tests skip and
the library still works — it has no runtime dependencies at all.
"""
import unittest

try:
    import pandas as pd
    HAVE_PANDAS = True
except ImportError:
    HAVE_PANDAS = False

import candlemath as cm
from tests.data import WILDER_CLOSES, HIGHS, LOWS, trending

PLACES = 10


def ref_sma(closes, period):
    return pd.Series(closes).rolling(period).mean().tolist()


def ref_stdev(closes, period):
    return pd.Series(closes).rolling(period).std(ddof=0).tolist()


def ref_wilder(values, period):
    """Wilder smoothing: mean of the first `period` samples, then recurrence."""
    s = pd.Series(values)
    out = [float("nan")] * len(s)
    if len(s) < period:
        return out
    out[period - 1] = s.iloc[:period].mean()
    for i in range(period, len(s)):
        out[i] = (out[i - 1] * (period - 1) + s.iloc[i]) / period
    return out


def ref_rsi(closes, period=14):
    s = pd.Series(closes)
    d = s.diff()
    up, dn = d.clip(lower=0), (-d).clip(lower=0)
    au = ref_wilder(up.iloc[1:].tolist(), period)
    ad = ref_wilder(dn.iloc[1:].tolist(), period)
    out = [None] * len(s)
    for off, (u, a) in enumerate(zip(au, ad)):
        if u != u or a != a:
            continue
        out[off + 1] = 100.0 if a == 0 else 100 - 100 / (1 + u / a)
    return out


def ref_true_range(h, l, c):
    H, L, C = pd.Series(h), pd.Series(l), pd.Series(c)
    pc = C.shift(1)
    tr = pd.concat([H - L, (H - pc).abs(), (L - pc).abs()], axis=1).max(axis=1)
    tr.iloc[0] = H.iloc[0] - L.iloc[0]
    return tr.tolist()


def ref_atr(h, l, c, period=14):
    return ref_wilder(ref_true_range(h, l, c), period)


def ref_ema(closes, period):
    """EMA seeded with the SMA of the first `period` values, matching the
    library. pandas' own ewm seeds differently, so we build the seed explicitly
    and let pandas run the recurrence from there."""
    s = pd.Series(closes)
    if len(s) < period:
        return [None] * len(s)
    seed = s.iloc[:period].mean()
    tail = pd.concat([pd.Series([seed]), s.iloc[period:]], ignore_index=True)
    sm = tail.ewm(span=period, adjust=False).mean().tolist()
    return [None] * (period - 1) + sm


@unittest.skipUnless(HAVE_PANDAS, "pandas not installed (test-only dependency)")
class TestAgainstPandas(unittest.TestCase):

    def _compare(self, ref, got, label, places=PLACES):
        self.assertEqual(len(ref), len(got), f"{label}: length differs")
        checked = 0
        for i, (a, b) in enumerate(zip(ref, got)):
            a_nan = a is None or a != a
            if a_nan or b is None:
                self.assertTrue(
                    a_nan and b is None,
                    f"{label}: definedness differs at {i} ({a!r} vs {b!r})")
                continue
            self.assertAlmostEqual(a, b, places=places,
                                   msg=f"{label}: mismatch at bar {i}")
            checked += 1
        self.assertGreater(checked, 0, f"{label}: nothing was actually compared")

    def test_sma(self):
        self._compare(ref_sma(WILDER_CLOSES, 10),
                      cm.sma(WILDER_CLOSES, 10), "sma")

    def test_stdev(self):
        self._compare(ref_stdev(WILDER_CLOSES, 10),
                      cm.stdev(WILDER_CLOSES, 10), "stdev")

    def test_rma(self):
        self._compare(ref_wilder(WILDER_CLOSES, 14),
                      cm.rma(WILDER_CLOSES, 14), "rma")

    def test_ema(self):
        self._compare(ref_ema(WILDER_CLOSES, 10),
                      cm.ema(WILDER_CLOSES, 10), "ema")

    def test_rsi(self):
        self._compare(ref_rsi(WILDER_CLOSES, 14),
                      cm.rsi(WILDER_CLOSES, 14), "rsi")

    def test_true_range(self):
        self._compare(ref_true_range(HIGHS, LOWS, WILDER_CLOSES),
                      cm.true_range(HIGHS, LOWS, WILDER_CLOSES), "true_range")

    def test_atr(self):
        self._compare(ref_atr(HIGHS, LOWS, WILDER_CLOSES, 14),
                      cm.atr(HIGHS, LOWS, WILDER_CLOSES, 14), "atr")

    def test_on_a_longer_series(self):
        """Short fixtures can hide drift that only accumulates over time."""
        h, l, c = trending(n=400, direction=1)
        self._compare(ref_rsi(c, 14), cm.rsi(c, 14), "rsi/long")
        self._compare(ref_atr(h, l, c, 14), cm.atr(h, l, c, 14), "atr/long")
        self._compare(ref_sma(c, 50), cm.sma(c, 50), "sma/long")


if __name__ == "__main__":
    unittest.main()
