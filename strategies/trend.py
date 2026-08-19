"""
Trend-following strategies (strategies 1–9).
"""
import itertools
import numpy as np
import pandas as pd
import ta

from .base import Strategy, SignalResult
from .indicators import ema, sma, rsi, macd, atr, adx, donchian, hull_ma, supertrend


# ---------------------------------------------------------------------------
# 1. EMA Crossover
# ---------------------------------------------------------------------------
class EMAcrossover(Strategy):
    name = "EMAcrossover"

    def signals(self, df: pd.DataFrame, fast: int = 13, slow: int = 55) -> SignalResult:
        fast_ema = ema(df["close"], fast)
        slow_ema = ema(df["close"], slow)
        entries = ((fast_ema > slow_ema) & (fast_ema.shift(1) <= slow_ema.shift(1))).fillna(False)
        exits   = ((fast_ema < slow_ema) & (fast_ema.shift(1) >= slow_ema.shift(1))).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        fast_vals = [5, 8, 13, 21]
        slow_vals = [21, 34, 55, 89, 144]
        return [
            {"fast": f, "slow": s}
            for f, s in itertools.product(fast_vals, slow_vals)
            if f < s
        ]


# ---------------------------------------------------------------------------
# 2. MACD Strategy
# ---------------------------------------------------------------------------
class MACDstrategy(Strategy):
    name = "MACDstrategy"

    def signals(self, df: pd.DataFrame, fast: int = 12, slow: int = 26,
                signal: int = 9) -> SignalResult:
        macd_line, signal_line, _ = macd(df["close"], fast=fast, slow=slow, signal=signal)
        entries = ((macd_line > signal_line) & (macd_line.shift(1) <= signal_line.shift(1))).fillna(False)
        exits   = ((macd_line < signal_line) & (macd_line.shift(1) >= signal_line.shift(1))).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"fast": f, "slow": s, "signal": sig}
            for f, s, sig in itertools.product([8, 12, 16], [21, 26, 34], [7, 9, 12])
            if f < s
        ]


# ---------------------------------------------------------------------------
# 3. Supertrend Strategy
# ---------------------------------------------------------------------------
class SupertrendStrategy(Strategy):
    name = "SupertrendStrategy"

    def signals(self, df: pd.DataFrame, period: int = 10,
                mult: float = 2.0) -> SignalResult:
        trend = supertrend(df["high"], df["low"], df["close"], period=period, mult=mult)
        entries = ((trend == 1) & (trend.shift(1) == -1)).fillna(False)
        exits   = ((trend == -1) & (trend.shift(1) == 1)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "mult": m}
            for p, m in itertools.product([7, 10, 14], [1.5, 2.0, 2.5, 3.0])
        ]


# ---------------------------------------------------------------------------
# 4. Donchian Breakout
# ---------------------------------------------------------------------------
class DonchianBreakout(Strategy):
    name = "DonchianBreakout"

    def signals(self, df: pd.DataFrame, period: int = 20) -> SignalResult:
        don_high, don_low = donchian(df["high"], df["low"], period=period)
        entries = (df["close"] > don_high.shift(1)).fillna(False)
        exits   = (df["close"] < don_low.shift(1)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"period": p} for p in [10, 20, 30, 50]]


# ---------------------------------------------------------------------------
# 5. ADX Trend
# ---------------------------------------------------------------------------
class ADXTrend(Strategy):
    name = "ADXTrend"

    def signals(self, df: pd.DataFrame, period: int = 14,
                adx_threshold: float = 25, ema_period: int = 100) -> SignalResult:
        adx_val = adx(df["high"], df["low"], df["close"], period=period)
        ema_val  = ema(df["close"], ema_period)
        entries = ((adx_val > adx_threshold) & (df["close"] > ema_val)).fillna(False)
        exits   = ((adx_val < adx_threshold) | (df["close"] < ema_val)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"period": p, "adx_threshold": t, "ema_period": e}
            for p, t, e in itertools.product([10, 14, 20], [20, 25, 30], [50, 100, 200])
        ]


# ---------------------------------------------------------------------------
# 6. Hull MA Cross
# ---------------------------------------------------------------------------
class HullMACross(Strategy):
    name = "HullMACross"

    def signals(self, df: pd.DataFrame, fast: int = 16, slow: int = 49) -> SignalResult:
        hfast = hull_ma(df["close"], fast)
        hslow = hull_ma(df["close"], slow)
        entries = ((hfast > hslow) & (hfast.shift(1) <= hslow.shift(1))).fillna(False)
        exits   = ((hfast < hslow) & (hfast.shift(1) >= hslow.shift(1))).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"fast": f, "slow": s}
            for f, s in itertools.product([9, 16, 25], [36, 49, 64])
            if f < s
        ]


# ---------------------------------------------------------------------------
# 7. Parabolic SAR
# ---------------------------------------------------------------------------
class ParabolicSAR(Strategy):
    name = "ParabolicSAR"

    def signals(self, df: pd.DataFrame, step: float = 0.02,
                max_step: float = 0.2) -> SignalResult:
        psar_ind = ta.trend.PSARIndicator(
            df["high"], df["low"], df["close"],
            step=step, max_step=max_step
        )
        psar = psar_ind.psar()
        entries = ((df["close"] > psar) & (df["close"].shift(1) <= psar.shift(1))).fillna(False)
        exits   = ((df["close"] < psar) & (df["close"].shift(1) >= psar.shift(1))).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"step": s, "max_step": ms}
            for s, ms in itertools.product([0.01, 0.02, 0.03], [0.1, 0.2, 0.3])
        ]


# ---------------------------------------------------------------------------
# 8. Ichimoku Strategy
# ---------------------------------------------------------------------------
class IchimokuStrategy(Strategy):
    name = "IchimokuStrategy"

    def signals(self, df: pd.DataFrame, tenkan: int = 9,
                kijun: int = 26) -> SignalResult:
        ichi = ta.trend.IchimokuIndicator(
            df["high"], df["low"],
            window1=tenkan, window2=kijun, window3=kijun * 2
        )
        senkou_a = ichi.ichimoku_a()
        senkou_b = ichi.ichimoku_b()
        cloud_top    = pd.concat([senkou_a, senkou_b], axis=1).max(axis=1)
        cloud_bottom = pd.concat([senkou_a, senkou_b], axis=1).min(axis=1)
        entries = (df["close"] > cloud_top).fillna(False)
        exits   = (df["close"] < cloud_bottom).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"tenkan": t, "kijun": k}
            for t, k in itertools.product([7, 9, 12], [22, 26, 34])
            if t < k
        ]


# ---------------------------------------------------------------------------
# 9. Triple EMA
# ---------------------------------------------------------------------------
class TripleEMA(Strategy):
    name = "TripleEMA"

    def signals(self, df: pd.DataFrame, fast: int = 8, mid: int = 21,
                slow: int = 55) -> SignalResult:
        ema_fast = ema(df["close"], fast)
        ema_mid  = ema(df["close"], mid)
        ema_slow = ema(df["close"], slow)
        entries = ((ema_fast > ema_mid) & (ema_mid > ema_slow)).fillna(False)
        exits   = (ema_fast < ema_mid).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"fast": f, "mid": m, "slow": s}
            for f, m, s in itertools.product([5, 8, 13], [21, 34], [55, 89])
            if f < m < s
        ]


__all__ = [
    "EMAcrossover",
    "MACDstrategy",
    "SupertrendStrategy",
    "DonchianBreakout",
    "ADXTrend",
    "HullMACross",
    "ParabolicSAR",
    "IchimokuStrategy",
    "TripleEMA",
]
