"""Technical indicators in plain Python — no dependencies, verified, causal."""
from .indicators import (  # noqa: F401
    sma, ema, rma, stdev, rsi, true_range, atr,
    macd, bollinger, adx, swing_points, cluster_levels,
)

__version__ = "0.1.0"
__all__ = [
    "sma", "ema", "rma", "stdev", "rsi", "true_range", "atr",
    "macd", "bollinger", "adx", "swing_points", "cluster_levels",
]
