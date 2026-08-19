"""
Volume-based strategies (strategies 28–31).
"""
import itertools
import numpy as np
import pandas as pd

from .base import Strategy, SignalResult
from .indicators import obv, cmf, sma, vwap_approx


# ---------------------------------------------------------------------------
# 28. OBV Trend
# ---------------------------------------------------------------------------
class OBVtrend(Strategy):
    name = "OBVtrend"

    def signals(self, df: pd.DataFrame, sma_period: int = 20) -> SignalResult:
        obv_val = obv(df["close"], df["volume"])
        obv_sma = sma(obv_val, sma_period)
        entries = (obv_val > obv_sma).fillna(False)
        exits   = (obv_val < obv_sma).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"sma_period": p} for p in [10, 20, 30, 50]]


# ---------------------------------------------------------------------------
# 29. CMF Strategy
# ---------------------------------------------------------------------------
class CMFstrategy(Strategy):
    name = "CMFstrategy"

    def signals(self, df: pd.DataFrame, period: int = 20,
                threshold: float = 0.1) -> SignalResult:
        cmf_val = cmf(df["high"], df["low"], df["close"], df["volume"], period=period)
        entries = (cmf_val > threshold).fillna(False)
        exits   = (cmf_val < -threshold).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "threshold": t}
            for p, t in itertools.product([10, 14, 20, 30], [0.05, 0.1, 0.15])
        ]


# ---------------------------------------------------------------------------
# 30. Volume Spike
# ---------------------------------------------------------------------------
class VolumeSpike(Strategy):
    name = "VolumeSpike"

    def signals(self, df: pd.DataFrame, period: int = 20,
                spike_mult: float = 2.5) -> SignalResult:
        vol_sma   = sma(df["volume"], period)
        vol_spike = df["volume"] > vol_sma * spike_mult
        bullish   = df["close"] > df["open"]

        entries = (vol_spike & bullish).fillna(False)
        exits   = ((df["volume"] < vol_sma) | (df["close"] < df["open"])).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "spike_mult": m}
            for p, m in itertools.product([10, 20], [2.0, 2.5, 3.0, 4.0])
        ]


# ---------------------------------------------------------------------------
# 31. VWAP Crossover
# ---------------------------------------------------------------------------
class VWAPcrossover(Strategy):
    name = "VWAPcrossover"

    def signals(self, df: pd.DataFrame, deviation: float = 1.0) -> SignalResult:
        vwap = vwap_approx(df["high"], df["low"], df["close"], df["volume"])
        entries = ((df["close"] > vwap) & (df["close"].shift(1) <= vwap.shift(1))).fillna(False)
        exits   = ((df["close"] < vwap) & (df["close"].shift(1) >= vwap.shift(1))).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"deviation": d} for d in [0.5, 1.0, 1.5]]


__all__ = [
    "OBVtrend",
    "CMFstrategy",
    "VolumeSpike",
    "VWAPcrossover",
]
