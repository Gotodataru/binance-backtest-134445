"""
Price-pattern strategies (strategies 32–35).
"""
import itertools
import numpy as np
import pandas as pd

from .base import Strategy, SignalResult
from .indicators import rsi


# ---------------------------------------------------------------------------
# 32. Dip Buying
# ---------------------------------------------------------------------------
class DipBuying(Strategy):
    name = "DipBuying"

    def signals(self, df: pd.DataFrame, down_days: int = 3,
                rsi_filter: int = 40) -> SignalResult:
        down = (df["close"] < df["close"].shift(1)).astype(int)
        # Rolling sum of consecutive down days
        consecutive_down = down.rolling(down_days).sum() >= down_days
        rsi_val = rsi(df["close"], period=14)
        low_rsi = rsi_val < rsi_filter

        entries = (consecutive_down & low_rsi).fillna(False)
        # Exit on first up day
        exits   = (df["close"] > df["close"].shift(1)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"down_days": d, "rsi_filter": r}
            for d, r in itertools.product([2, 3, 4, 5], [30, 40, 50])
        ]


# ---------------------------------------------------------------------------
# 33. Pivot Bounce
# ---------------------------------------------------------------------------
class PivotBounce(Strategy):
    name = "PivotBounce"

    def signals(self, df: pd.DataFrame, lookback: int = 10,
                buffer: float = 0.005) -> SignalResult:
        pivot_low = df["low"].rolling(lookback).min()
        near_pivot = df["close"] < pivot_low * (1 + buffer)
        entries = near_pivot.fillna(False)
        exits   = (df["close"] > pivot_low * (1 + 2 * buffer) * 1.01).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"lookback": lb, "buffer": buf}
            for lb, buf in itertools.product([5, 10, 20], [0.001, 0.005])
        ]


# ---------------------------------------------------------------------------
# 34. Gap Fill
# ---------------------------------------------------------------------------
class GapFill(Strategy):
    name = "GapFill"

    def signals(self, df: pd.DataFrame, min_gap: float = 0.01) -> SignalResult:
        prev_close = df["close"].shift(1)
        gap_down   = df["open"] < prev_close * (1 - min_gap)
        entries    = gap_down.fillna(False)
        exits      = (df["close"] >= prev_close).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"min_gap": g} for g in [0.005, 0.01, 0.02]]


# ---------------------------------------------------------------------------
# 35. Inside Bar Breakout
# ---------------------------------------------------------------------------
class InsideBarBreakout(Strategy):
    name = "InsideBarBreakout"

    def signals(self, df: pd.DataFrame, lookback: int = 1) -> SignalResult:
        ref_high = df["high"].shift(lookback)
        ref_low  = df["low"].shift(lookback)
        inside_bar = (df["high"] < ref_high) & (df["low"] > ref_low)
        # Entry when price breaks above the reference bar's high after inside bar
        breakout = (df["close"] > ref_high) & inside_bar.shift(1).fillna(False)
        entries  = breakout.fillna(False)
        exits    = (df["close"] < ref_low).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"lookback": lb} for lb in [1, 2, 3]]


__all__ = [
    "DipBuying",
    "PivotBounce",
    "GapFill",
    "InsideBarBreakout",
]
