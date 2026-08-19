"""
Momentum strategies (strategies 18–22).
"""
import itertools
import numpy as np
import pandas as pd

from .base import Strategy, SignalResult
from .indicators import roc, sma, bollinger, keltner, bb_width


# ---------------------------------------------------------------------------
# 18. Absolute Momentum
# ---------------------------------------------------------------------------
class AbsoluteMomentum(Strategy):
    name = "AbsoluteMomentum"

    def signals(self, df: pd.DataFrame, period: int = 20) -> SignalResult:
        entries = (df["close"] > df["close"].shift(period)).fillna(False)
        exits   = (df["close"] < df["close"].shift(period)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"period": p} for p in [10, 20, 30, 60, 90]]


# ---------------------------------------------------------------------------
# 19. Dual Momentum
# ---------------------------------------------------------------------------
class DualMomentum(Strategy):
    name = "DualMomentum"

    def signals(self, df: pd.DataFrame, short_period: int = 20,
                long_period: int = 60) -> SignalResult:
        roc_short = roc(df["close"], period=short_period)
        roc_long  = roc(df["close"], period=long_period)
        entries = ((roc_short > 0) & (roc_long > 0)).fillna(False)
        exits   = (roc_short < 0).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"short_period": sp, "long_period": lp}
            for sp, lp in itertools.product([10, 20, 30], [60, 90, 120])
            if sp < lp
        ]


# ---------------------------------------------------------------------------
# 20. ROC Threshold
# ---------------------------------------------------------------------------
class ROCthreshold(Strategy):
    name = "ROCthreshold"

    def signals(self, df: pd.DataFrame, period: int = 10,
                threshold: float = 2.0) -> SignalResult:
        roc_val = roc(df["close"], period=period)
        entries = (roc_val > threshold).fillna(False)
        exits   = (roc_val < -threshold).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "threshold": t}
            for p, t in itertools.product([5, 10, 20, 30], [1, 2, 3, 5])
        ]


# ---------------------------------------------------------------------------
# 21. Squeeze Momentum
# ---------------------------------------------------------------------------
class SqueezeMomentum(Strategy):
    name = "SqueezeMomentum"

    def signals(self, df: pd.DataFrame, bb_period: int = 20,
                bb_std: float = 2.0, kc_mult: float = 1.5) -> SignalResult:
        # Bollinger Bands
        bb_upper, bb_mid, bb_lower = bollinger(df["close"], period=bb_period, std=bb_std)
        # Keltner Channel
        kc_upper, kc_mid, kc_lower = keltner(df["high"], df["low"], df["close"],
                                              period=bb_period, mult=kc_mult)
        # Squeeze: BB inside KC
        squeeze = (bb_upper < kc_upper) & (bb_lower > kc_lower)
        squeeze_release = squeeze.shift(1).fillna(False) & ~squeeze
        momentum_pos = (df["close"] > bb_mid).fillna(False)

        entries = (squeeze_release & momentum_pos).fillna(False)
        exits   = (~momentum_pos).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"bb_period": 20, "bb_std": s, "kc_mult": k}
            for s, k in itertools.product([1.5, 2.0], [1.0, 1.5])
        ]


# ---------------------------------------------------------------------------
# 22. Price-Volume Momentum
# ---------------------------------------------------------------------------
class PriceVolumeMomentum(Strategy):
    name = "PriceVolumeMomentum"

    def signals(self, df: pd.DataFrame, price_p: int = 10,
                vol_p: int = 10) -> SignalResult:
        roc_price  = roc(df["close"], period=price_p)
        vol_sma    = sma(df["volume"], vol_p)
        vol_surge  = df["volume"] > vol_sma * 1.5
        entries = ((roc_price > 0) & vol_surge).fillna(False)
        exits   = (roc_price < 0).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"price_p": pp, "vol_p": vp}
            for pp, vp in itertools.product([10, 20], [5, 10, 20])
        ]


__all__ = [
    "AbsoluteMomentum",
    "DualMomentum",
    "ROCthreshold",
    "SqueezeMomentum",
    "PriceVolumeMomentum",
]
