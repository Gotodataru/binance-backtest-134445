"""
Volatility-based strategies (strategies 23–27).
"""
import itertools
import numpy as np
import pandas as pd

from .base import Strategy, SignalResult
from .indicators import atr, keltner, bollinger, bb_width, rsi, sma, hv


# ---------------------------------------------------------------------------
# 23. ATR Breakout
# ---------------------------------------------------------------------------
class ATRbreakout(Strategy):
    name = "ATRbreakout"

    def signals(self, df: pd.DataFrame, period: int = 14,
                mult: float = 1.5) -> SignalResult:
        atr_val = atr(df["high"], df["low"], df["close"], period=period)
        entries = (df["close"] > df["close"].shift(1) + atr_val * mult).fillna(False)
        exits   = (df["close"] < df["close"].shift(1) - atr_val * mult).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "mult": m}
            for p, m in itertools.product([7, 10, 14, 20], [1.0, 1.5, 2.0, 2.5])
        ]


# ---------------------------------------------------------------------------
# 24. Keltner Breakout
# ---------------------------------------------------------------------------
class KeltnerBreakout(Strategy):
    name = "KeltnerBreakout"

    def signals(self, df: pd.DataFrame, period: int = 20,
                mult: float = 2.0) -> SignalResult:
        kc_upper, kc_mid, kc_lower = keltner(
            df["high"], df["low"], df["close"], period=period, mult=mult
        )
        entries = (df["close"] > kc_upper).fillna(False)
        exits   = (df["close"] < kc_lower).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "mult": m}
            for p, m in itertools.product([15, 20, 30], [1.5, 2.0, 2.5])
        ]


# ---------------------------------------------------------------------------
# 25. BB Width Squeeze
# ---------------------------------------------------------------------------
class BBWidthSqueeze(Strategy):
    name = "BBWidthSqueeze"

    def signals(self, df: pd.DataFrame, period: int = 20,
                width_threshold: float = 0.1) -> SignalResult:
        _, bb_mid, _ = bollinger(df["close"], period=period, std=2.0)
        bbw = bb_width(df["close"], period=period, std=2.0)

        squeeze = bbw < width_threshold
        squeeze_release = squeeze.shift(1).fillna(False) & ~squeeze
        above_sma = (df["close"] > bb_mid).fillna(False)

        entries = (squeeze_release & above_sma).fillna(False)
        exits   = (~above_sma).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "width_threshold": wt}
            for p, wt in itertools.product([20, 30], [0.05, 0.1, 0.15])
        ]


# ---------------------------------------------------------------------------
# 26. Volatility Regime (ATR percentile filter + RSI reversion)
# ---------------------------------------------------------------------------
class VolatilityRegime(Strategy):
    name = "VolatilityRegime"

    def signals(self, df: pd.DataFrame, atr_period: int = 14,
                low_vol_pct: int = 33) -> SignalResult:
        atr_val = atr(df["high"], df["low"], df["close"], period=atr_period)
        rsi_val = rsi(df["close"], period=14)

        # Rolling percentile rank over 252 bars
        atr_rank = atr_val.rolling(252, min_periods=50).rank(pct=True) * 100
        low_vol  = atr_rank < low_vol_pct

        # RSI reversion signals, only in low-volatility regime
        rsi_entry = (rsi_val < 30).fillna(False)
        rsi_exit  = (rsi_val > 70).fillna(False)

        entries = (rsi_entry & low_vol).fillna(False)
        exits   = rsi_exit.fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"atr_period": p, "low_vol_pct": pct}
            for p, pct in itertools.product([14, 20], [25, 33, 50])
        ]


# ---------------------------------------------------------------------------
# 27. HV Reversion
# ---------------------------------------------------------------------------
class HVreversion(Strategy):
    name = "HVreversion"

    def signals(self, df: pd.DataFrame, period: int = 20,
                threshold: float = 1.5) -> SignalResult:
        hv_val   = hv(df["close"], period=period)
        hv_mean  = hv_val.rolling(100, min_periods=20).mean()
        sma_val  = sma(df["close"], 20)

        high_vol = (hv_val > hv_mean * threshold).fillna(False)
        below_sma = (df["close"] < sma_val).fillna(False)

        entries = (high_vol & below_sma).fillna(False)
        exits   = (df["close"] > sma_val).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "threshold": t}
            for p, t in itertools.product([10, 20, 30], [1.0, 1.5, 2.0])
        ]


__all__ = [
    "ATRbreakout",
    "KeltnerBreakout",
    "BBWidthSqueeze",
    "VolatilityRegime",
    "HVreversion",
]
