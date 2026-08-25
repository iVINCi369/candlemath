"""
Technical indicators in plain Python.

Two invariants hold for every function in this module, and the test suite
enforces both:

1. **Same length as the input.** A returned series always has exactly as many
   elements as the price series you passed in. Positions where the indicator is
   not yet defined hold ``None`` rather than being dropped. This is what makes
   it safe to zip series together without silently shifting one against another.

2. **Causality.** The value at index ``i`` depends only on inputs at indices
   ``<= i``. Appending new bars never changes an already-computed value. This is
   checked directly: every indicator is computed over a full series and over a
   truncated prefix of it, and the overlapping values must match exactly.

The second property is the one that matters for backtesting. An indicator that
quietly looks ahead produces a strategy that is profitable in a test and
worthless in the market.
"""
from __future__ import annotations

__all__ = [
    "sma", "ema", "rma", "stdev", "rsi", "true_range", "atr",
    "macd", "bollinger", "adx", "swing_points", "cluster_levels",
]


def sma(values: list[float], period: int) -> list[float | None]:
    """Simple moving average."""
    out: list[float | None] = [None] * len(values)
    if period <= 0 or len(values) < period:
        return out
    run = sum(values[:period])
    out[period - 1] = run / period
    for i in range(period, len(values)):
        run += values[i] - values[i - period]
        out[i] = run / period
    return out


def ema(values: list[float], period: int) -> list[float | None]:
    """Exponential moving average, seeded with the SMA of the first `period`
    values.

    The seeding choice matters. Seeding with the first value instead (what
    ``pandas.Series.ewm(adjust=False)`` does) gives visibly different numbers
    for the first few dozen bars before the difference decays.
    """
    out: list[float | None] = [None] * len(values)
    if period <= 0 or len(values) < period:
        return out
    k = 2.0 / (period + 1)
    prev = sum(values[:period]) / period
    out[period - 1] = prev
    for i in range(period, len(values)):
        prev = values[i] * k + prev * (1 - k)
        out[i] = prev
    return out


def rma(values: list[float], period: int) -> list[float | None]:
    """Wilder's smoothing (also written RMA or SMMA).

    **This is not an EMA.** Wilder's recurrence weights the new sample by
    ``1 / period``; an EMA of the same period weights it by ``2 / (period + 1)``.
    Substituting one for the other is the single most common bug in hand-rolled
    RSI, ATR and ADX implementations — the output still looks plausible, which
    is exactly why it survives review.
    """
    out: list[float | None] = [None] * len(values)
    if period <= 0 or len(values) < period:
        return out
    prev = sum(values[:period]) / period
    out[period - 1] = prev
    for i in range(period, len(values)):
        prev = (prev * (period - 1) + values[i]) / period
        out[i] = prev
    return out


def stdev(values: list[float], period: int) -> list[float | None]:
    """Rolling population standard deviation (denominator ``n``, not ``n-1``),
    matching the convention used by Bollinger Bands."""
    out: list[float | None] = [None] * len(values)
    if period <= 1 or len(values) < period:
        return out
    for i in range(period - 1, len(values)):
        win = values[i - period + 1:i + 1]
        m = sum(win) / period
        out[i] = (sum((v - m) ** 2 for v in win) / period) ** 0.5
    return out


def rsi(closes: list[float], period: int = 14) -> list[float | None]:
    """Relative Strength Index, using Wilder's smoothing.

    The first defined value sits at index ``period`` — it needs ``period``
    changes, and ``n`` closes give ``n - 1`` changes.
    """
    n = len(closes)
    out: list[float | None] = [None] * n
    if n < period + 1:
        return out
    gains = [0.0] * n
    losses = [0.0] * n
    for i in range(1, n):
        d = closes[i] - closes[i - 1]
        gains[i] = d if d > 0 else 0.0
        losses[i] = -d if d < 0 else 0.0
    # smooth from index 1: element 0 is not a change, it is the starting point
    ag = rma(gains[1:], period)
    al = rma(losses[1:], period)
    for i, (g, l) in enumerate(zip(ag, al), start=1):
        if g is None or l is None:
            continue
        out[i] = 100.0 if l == 0 else 100.0 - 100.0 / (1.0 + g / l)
    return out


def true_range(highs: list[float], lows: list[float],
               closes: list[float]) -> list[float]:
    """True range. Unlike the other functions this one has no undefined
    positions: the first bar falls back to its own high-low range, since there
    is no previous close to gap from."""
    tr = [highs[0] - lows[0]]
    for i in range(1, len(closes)):
        tr.append(max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        ))
    return tr


def atr(highs: list[float], lows: list[float], closes: list[float],
        period: int = 14) -> list[float | None]:
    """Average True Range (Wilder-smoothed true range)."""
    return rma(true_range(highs, lows, closes), period)


def macd(closes: list[float], fast: int = 12, slow: int = 26,
         signal: int = 9):
    """MACD. Returns ``(macd_line, signal_line, histogram)``, each the same
    length as ``closes``."""
    ef, es = ema(closes, fast), ema(closes, slow)
    line: list[float | None] = [
        None if (a is None or b is None) else a - b for a, b in zip(ef, es)
    ]
    start = next((i for i, v in enumerate(line) if v is not None), None)
    sig: list[float | None] = [None] * len(closes)
    hist: list[float | None] = [None] * len(closes)
    if start is not None:
        s = ema([v for v in line[start:]], signal)  # type: ignore[arg-type]
        for off, v in enumerate(s):
            sig[start + off] = v
        for i in range(len(closes)):
            if line[i] is not None and sig[i] is not None:
                hist[i] = line[i] - sig[i]  # type: ignore[operator]
    return line, sig, hist


def bollinger(closes: list[float], period: int = 20, mult: float = 2.0):
    """Bollinger Bands. Returns ``(upper, middle, lower)``."""
    mid = sma(closes, period)
    sd = stdev(closes, period)
    up = [None if (m is None or s is None) else m + mult * s
          for m, s in zip(mid, sd)]
    lo = [None if (m is None or s is None) else m - mult * s
          for m, s in zip(mid, sd)]
    return up, mid, lo


def adx(highs: list[float], lows: list[float], closes: list[float],
        period: int = 14):
    """Average Directional Index. Returns ``(adx, di_plus, di_minus)``.

    ADX needs roughly ``2 * period`` bars before it produces anything: one
    smoothing pass builds the directional indicators, a second smooths DX.
    """
    n = len(closes)
    empty: list[float | None] = [None] * n
    if n < period * 2 + 1:
        return empty, empty[:], empty[:]

    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        up_move = highs[i] - highs[i - 1]
        down_move = lows[i - 1] - lows[i]
        plus_dm[i] = up_move if (up_move > down_move and up_move > 0) else 0.0
        minus_dm[i] = down_move if (down_move > up_move and down_move > 0) else 0.0

    tr = true_range(highs, lows, closes)
    # all three series are smoothed from index 1 so they stay aligned
    str_ = rma(tr[1:], period)
    sp = rma(plus_dm[1:], period)
    sm = rma(minus_dm[1:], period)

    di_p: list[float | None] = [None] * n
    di_m: list[float | None] = [None] * n
    dx_vals: list[float] = []
    dx_idx: list[int] = []
    for off in range(len(str_)):
        i = off + 1
        t, p, m = str_[off], sp[off], sm[off]
        if t is None or p is None or m is None or t == 0:
            continue
        dp = 100.0 * p / t
        dm = 100.0 * m / t
        di_p[i], di_m[i] = dp, dm
        s = dp + dm
        if s > 0:
            dx_vals.append(100.0 * abs(dp - dm) / s)
            dx_idx.append(i)

    out_adx: list[float | None] = [None] * n
    for off, v in enumerate(rma(dx_vals, period)):
        if v is not None:
            out_adx[dx_idx[off]] = v
    return out_adx, di_p, di_m


def swing_points(highs: list[float], lows: list[float],
                 left: int = 2, right: int = 2):
    """Fractal swing highs and lows. Returns ``(highs, lows)`` as lists of
    ``(index, price)``.

    A pivot is only confirmed once ``right`` further bars have printed, so the
    last ``right`` bars never yield one. That lag is deliberate: a pivot you can
    "see" on the current bar is a pivot that used future data.
    """
    hi, lo = [], []
    for i in range(left, len(highs) - right):
        win_h = highs[i - left:i + right + 1]
        win_l = lows[i - left:i + right + 1]
        if highs[i] == max(win_h) and win_h.count(highs[i]) == 1:
            hi.append((i, highs[i]))
        if lows[i] == min(win_l) and win_l.count(lows[i]) == 1:
            lo.append((i, lows[i]))
    return hi, lo


def cluster_levels(points: list[tuple[int, float]],
                   tolerance_pct: float = 0.6) -> list[dict]:
    """Collapse nearby swing points into price levels.

    Each result is ``{"price", "touches", "last_idx"}``. More touches means the
    level was respected more often, which is the usual proxy for how much it
    matters.
    """
    if not points:
        return []
    ordered = sorted(points, key=lambda p: p[1])
    clusters: list[list[tuple[int, float]]] = [[ordered[0]]]
    for pt in ordered[1:]:
        ref = clusters[-1][-1][1]
        if abs(pt[1] - ref) / ref * 100 <= tolerance_pct:
            clusters[-1].append(pt)
        else:
            clusters.append([pt])
    return [
        {
            "price": sum(p[1] for p in c) / len(c),
            "touches": len(c),
            "last_idx": max(p[0] for p in c),
        }
        for c in clusters
    ]
