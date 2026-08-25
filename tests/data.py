"""Shared fixtures.

WILDER_CLOSES is the closing-price series from J. Welles Wilder's original
RSI worked example in *New Concepts in Technical Trading Systems* (1978). It is
the series every reference implementation is checked against.
"""

WILDER_CLOSES = [
    44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
    45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64,
    46.21, 46.25, 45.71, 46.45, 45.78, 45.35, 44.03, 44.18, 44.22, 44.57,
    43.42, 42.66, 43.13,
]

# RSI(14) as printed in the widely reproduced table for the series above,
# indices 14..32. See tests/test_reference.py for why we allow 0.08 of slack.
WILDER_RSI_14 = [
    70.53, 66.32, 66.55, 69.41, 66.36, 57.97, 62.93, 63.26, 56.06, 62.38,
    54.71, 50.42, 39.99, 41.46, 41.87, 45.46, 37.30, 33.08, 37.77,
]

HIGHS = [c + 0.6 for c in WILDER_CLOSES]
LOWS = [c - 0.6 for c in WILDER_CLOSES]


def trending(n: int = 120, direction: int = 1, start: float = 100.0,
             step: float = 0.7, wick: float = 0.4):
    """A clean directional series — used to assert that ADX and the DI pair
    behave the way the definitions say they should."""
    highs, lows, closes = [], [], []
    p = start
    for _ in range(n):
        p += direction * step
        highs.append(p + wick)
        lows.append(p - wick)
        closes.append(p)
    return highs, lows, closes
