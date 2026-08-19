"""
Mean-reversion strategies (strategies 10–17).
"""
import itertools
import numpy as np
import pandas as pd

from .base import Strategy, SignalResult
from .indicators import rsi, bollinger, zscore, cci, stochastic, williams_r, vwap_approx


# ---------------------------------------------------------------------------
# 10. RSI Reversion
# ---------------------------------------------------------------------------
class RSIreversion(Strategy):
    name = "RSIreversion"

    def signals(self, df: pd.DataFrame, period: int = 14,
                oversold: float = 30, overbought: float = 70) -> SignalResult:
        rsi_val = rsi(df["close"], period=period)
        entries = ((rsi_val > oversold) & (rsi_val.shift(1) <= oversold)).fillna(False)
        exits   = ((rsi_val > overbought) & (rsi_val.shift(1) <= overbought)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "oversold": os, "overbought": ob}
            for p, os, ob in itertools.product(
                [7, 9, 14, 21],
                [20, 25, 30, 35],
                [65, 70, 75, 80],
            )
            if os < ob
        ]


# ---------------------------------------------------------------------------
# 11. Bollinger Bands Reversion
# ---------------------------------------------------------------------------
class BollingerBandsReversion(Strategy):
    name = "BollingerBandsReversion"

    def signals(self, df: pd.DataFrame, period: int = 20,
                std: float = 2.0) -> SignalResult:
        upper, mid, lower = bollinger(df["close"], period=period, std=std)
        entries = (df["close"] < lower).fillna(False)
        exits   = (df["close"] > upper).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "std": s}
            for p, s in itertools.product([10, 15, 20, 30], [1.5, 2.0, 2.5])
        ]


# ---------------------------------------------------------------------------
# 12. Z-Score Reversion
# ---------------------------------------------------------------------------
class ZscoreReversion(Strategy):
    name = "ZscoreReversion"

    def signals(self, df: pd.DataFrame, window: int = 20,
                entry_z: float = -2.0, exit_z: float = 0.0) -> SignalResult:
        z = zscore(df["close"], window=window)
        entries = (z < entry_z).fillna(False)
        exits   = (z > exit_z).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"window": w, "entry_z": ez, "exit_z": xz}
            for w, ez, xz in itertools.product(
                [20, 30, 50, 100],
                [-2.0, -1.5],
                [0.0, 0.5],
            )
        ]


# ---------------------------------------------------------------------------
# 13. CCI Reversion
# ---------------------------------------------------------------------------
class CCIreversion(Strategy):
    name = "CCIreversion"

    def signals(self, df: pd.DataFrame, period: int = 14,
                oversold: float = -100, overbought: float = 100) -> SignalResult:
        cci_val = cci(df["high"], df["low"], df["close"], period=period)
        entries = ((cci_val > oversold) & (cci_val.shift(1) <= oversold)).fillna(False)
        exits   = ((cci_val > overbought) & (cci_val.shift(1) <= overbought)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "oversold": os, "overbought": ob}
            for p, os, ob in itertools.product(
                [10, 14, 20, 30],
                [-100, -150, -200],
                [100, 150, 200],
            )
        ]


# ---------------------------------------------------------------------------
# 14. Stochastic Reversion
# ---------------------------------------------------------------------------
class StochasticReversion(Strategy):
    name = "StochasticReversion"

    def signals(self, df: pd.DataFrame, k: int = 14, d: int = 3,
                oversold: float = 20, overbought: float = 80) -> SignalResult:
        stoch_k, stoch_d = stochastic(df["high"], df["low"], df["close"], k=k, d=d)
        entries = ((stoch_k > oversold) & (stoch_k.shift(1) <= oversold)).fillna(False)
        exits   = ((stoch_k > overbought) & (stoch_k.shift(1) <= overbought)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"k": k_val, "d": d_val, "oversold": os, "overbought": ob}
            for k_val, d_val, os, ob in itertools.product(
                [5, 9, 14],
                [3, 5],
                [20, 25],
                [75, 80],
            )
        ]


# ---------------------------------------------------------------------------
# 15. Williams %R Reversion
# ---------------------------------------------------------------------------
class WilliamsRreversion(Strategy):
    name = "WilliamsRreversion"

    def signals(self, df: pd.DataFrame, period: int = 14,
                oversold: float = -80, overbought: float = -20) -> SignalResult:
        wr = williams_r(df["high"], df["low"], df["close"], period=period)
        entries = ((wr > oversold) & (wr.shift(1) <= oversold)).fillna(False)
        exits   = ((wr > overbought) & (wr.shift(1) <= overbought)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "oversold": os, "overbought": ob}
            for p, os, ob in itertools.product(
                [7, 10, 14, 21],
                [-80, -85],
                [-20, -15],
            )
        ]


# ---------------------------------------------------------------------------
# 16. Percent-B Reversion
# ---------------------------------------------------------------------------
class PercentBReversion(Strategy):
    name = "PercentBReversion"

    def signals(self, df: pd.DataFrame, period: int = 20,
                std: float = 2.0) -> SignalResult:
        upper, mid, lower = bollinger(df["close"], period=period, std=std)
        band_width = (upper - lower).replace(0, np.nan)
        percent_b  = (df["close"] - lower) / band_width
        entries = (percent_b < 0).fillna(False)
        exits   = (percent_b > 1).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "std": s}
            for p, s in itertools.product([15, 20, 30], [1.5, 2.0, 2.5])
        ]


# ---------------------------------------------------------------------------
# 17. VWAP Reversion
# ---------------------------------------------------------------------------
class VWAPreversion(Strategy):
    name = "VWAPreversion"

    def signals(self, df: pd.DataFrame, deviation: float = 1.5) -> SignalResult:
        vwap = vwap_approx(df["high"], df["low"], df["close"], df["volume"])
        lower_band = vwap * (1 - deviation / 100)
        entries = (df["close"] < lower_band).fillna(False)
        exits   = (df["close"] > vwap).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"deviation": d} for d in [1.0, 1.5, 2.0, 2.5]]


__all__ = [
    "RSIreversion",
    "BollingerBandsReversion",
    "ZscoreReversion",
    "CCIreversion",
    "StochasticReversion",
    "WilliamsRreversion",
    "PercentBReversion",
    "VWAPreversion",
]
