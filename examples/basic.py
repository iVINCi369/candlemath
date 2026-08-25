"""A minimal end-to-end example: load candles, compute indicators, read the
last defined value of each.

Run with:  python examples/basic.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import candlemath as cm


def synthetic_candles(n: int = 300):
    """Deterministic pseudo-random walk — keeps the example dependency-free
    and its output reproducible."""
    highs, lows, closes = [], [], []
    price, seed = 100.0, 12345
    for _ in range(n):
        seed = (1103515245 * seed + 12345) % (1 << 31)
        drift = ((seed / (1 << 31)) - 0.48) * 2.0
        price = max(1.0, price + drift)
        highs.append(price + abs(drift) * 0.6)
        lows.append(price - abs(drift) * 0.6)
        closes.append(price)
    return highs, lows, closes


def last(series):
    """Last defined value — indicators return None for the warm-up period."""
    for v in reversed(series):
        if v is not None:
            return v
    return None


def main():
    highs, lows, closes = synthetic_candles()

    rsi = cm.rsi(closes, 14)
    atr = cm.atr(highs, lows, closes, 14)
    adx_v, di_p, di_m = cm.adx(highs, lows, closes, 14)
    macd_line, macd_sig, macd_hist = cm.macd(closes)
    bb_up, bb_mid, bb_lo = cm.bollinger(closes, 20, 2.0)

    price = closes[-1]
    print(f"bars            {len(closes)}")
    print(f"last close      {price:.2f}")
    print(f"EMA 21 / 50     {last(cm.ema(closes, 21)):.2f} / "
          f"{last(cm.ema(closes, 50)):.2f}")
    print(f"RSI 14          {last(rsi):.1f}")
    print(f"ATR 14          {last(atr):.2f}  ({last(atr) / price * 100:.2f}% "
          f"of price)")
    print(f"ADX 14          {last(adx_v):.1f}  "
          f"(+DI {last(di_p):.1f} / -DI {last(di_m):.1f})")
    print(f"MACD hist       {last(macd_hist):+.3f}")
    print(f"Bollinger       {last(bb_lo):.2f} .. {last(bb_up):.2f}")

    # Swing pivots and the levels they cluster into.
    hi, lo = cm.swing_points(highs, lows, left=3, right=3)
    levels = cm.cluster_levels(hi + lo, tolerance_pct=0.8)
    strong = sorted(levels, key=lambda x: -x["touches"])[:3]
    print("\ntop levels by touches:")
    for lv in strong:
        side = "above" if lv["price"] > price else "below"
        print(f"  {lv['price']:8.2f}  {lv['touches']} touches  ({side})")

    # Every series is the same length as the input — safe to zip.
    assert len(rsi) == len(atr) == len(closes)
    print("\nall series aligned with the input series")


if __name__ == "__main__":
    main()
