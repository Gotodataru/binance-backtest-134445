"""
Combo (multi-indicator) strategies (strategies 36–42).
"""
import itertools
import numpy as np
import pandas as pd

from .base import Strategy, SignalResult
from .indicators import (
    ema, sma, rsi, macd, bollinger, adx, donchian, supertrend
)


# ---------------------------------------------------------------------------
# 36. BB + RSI Combo
# ---------------------------------------------------------------------------
class BBRSIcombo(Strategy):
    name = "BBRSIcombo"

    def signals(self, df: pd.DataFrame, bb_period: int = 20, std: float = 2.0,
                rsi_period: int = 14, rsi_os: float = 30) -> SignalResult:
        bb_upper, bb_mid, bb_lower = bollinger(df["close"], period=bb_period, std=std)
        rsi_val  = rsi(df["close"], period=rsi_period)

        entries = ((df["close"] < bb_lower) & (rsi_val < rsi_os)).fillna(False)
        exits   = ((df["close"] > bb_upper) | (rsi_val > 70)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"bb_period": bp, "std": 2.0, "rsi_period": rp, "rsi_os": ro}
            for bp, rp, ro in itertools.product([15, 20], [7, 14], [30, 35])
        ]


# ---------------------------------------------------------------------------
# 37. MACD + RSI Combo
# ---------------------------------------------------------------------------
class MACDRSIcombo(Strategy):
    name = "MACDRSIcombo"

    def signals(self, df: pd.DataFrame, rsi_filter: float = 50) -> SignalResult:
        macd_line, signal_line, _ = macd(df["close"], fast=12, slow=26, signal=9)
        rsi_val = rsi(df["close"], period=14)

        macd_cross_up = ((macd_line > signal_line) &
                         (macd_line.shift(1) <= signal_line.shift(1)))
        entries = (macd_cross_up & (rsi_val > rsi_filter)).fillna(False)
        exits   = ((macd_line < signal_line) &
                   (macd_line.shift(1) >= signal_line.shift(1))).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"rsi_filter": f} for f in [40, 50, 60]]


# ---------------------------------------------------------------------------
# 38. EMA + Volume Combo
# ---------------------------------------------------------------------------
class EMAVolumecombo(Strategy):
    name = "EMAVolumecombo"

    def signals(self, df: pd.DataFrame, ema_period: int = 50,
                vol_mult: float = 2.0) -> SignalResult:
        ema_val  = ema(df["close"], ema_period)
        vol_sma  = sma(df["volume"], 20)
        vol_surge = df["volume"] > vol_sma * vol_mult

        entries = ((df["close"] > ema_val) & vol_surge).fillna(False)
        exits   = (df["close"] < ema_val).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"ema_period": ep, "vol_mult": vm}
            for ep, vm in itertools.product([20, 50, 100], [1.5, 2.0, 2.5])
        ]


# ---------------------------------------------------------------------------
# 39. Supertrend + RSI
# ---------------------------------------------------------------------------
class SupertrendRSI(Strategy):
    name = "SupertrendRSI"

    def signals(self, df: pd.DataFrame, st_period: int = 10,
                st_mult: float = 2.5, rsi_threshold: float = 50) -> SignalResult:
        from .indicators import supertrend as _supertrend
        trend   = _supertrend(df["high"], df["low"], df["close"],
                              period=st_period, mult=st_mult)
        rsi_val = rsi(df["close"], period=14)

        entries = ((trend == 1) & (rsi_val > rsi_threshold)).fillna(False)
        exits   = (trend == -1).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"st_period": p, "st_mult": m, "rsi_threshold": r}
            for p, m, r in itertools.product([10, 14], [2.0, 2.5, 3.0], [40, 50, 60])
        ]


# ---------------------------------------------------------------------------
# 40. Donchian + ADX
# ---------------------------------------------------------------------------
class DonchianADX(Strategy):
    name = "DonchianADX"

    def signals(self, df: pd.DataFrame, don_period: int = 20,
                adx_threshold: float = 25) -> SignalResult:
        don_high, don_low = donchian(df["high"], df["low"], period=don_period)
        adx_val = adx(df["high"], df["low"], df["close"], period=14)

        breakout = df["close"] > don_high.shift(1)
        strong   = adx_val > adx_threshold

        entries  = (breakout & strong).fillna(False)
        exits    = (df["close"] < don_low).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"don_period": dp, "adx_threshold": at}
            for dp, at in itertools.product([20, 50], [20, 25, 30])
        ]


# ---------------------------------------------------------------------------
# 41. MA Cross + MACD Confirm
# ---------------------------------------------------------------------------
class MACrossMACD(Strategy):
    name = "MACrossMACD"

    def signals(self, df: pd.DataFrame, ema_fast: int = 21,
                ema_slow: int = 55,
                macd_signal_confirm: bool = True) -> SignalResult:
        fast_ema  = ema(df["close"], ema_fast)
        slow_ema  = ema(df["close"], ema_slow)
        macd_line, signal_line, _ = macd(df["close"], fast=12, slow=26, signal=9)

        cross_up   = (fast_ema > slow_ema) & (fast_ema.shift(1) <= slow_ema.shift(1))
        cross_down = (fast_ema < slow_ema) & (fast_ema.shift(1) >= slow_ema.shift(1))

        if macd_signal_confirm:
            entries = (cross_up & (macd_line > 0)).fillna(False)
        else:
            entries = cross_up.fillna(False)

        exits = cross_down.fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"ema_fast": f, "ema_slow": s, "macd_signal_confirm": True}
            for f, s in itertools.product([13, 21], [55, 89])
            if f < s
        ]


# ---------------------------------------------------------------------------
# 42. Triple Screen
# ---------------------------------------------------------------------------
class TripleScreen(Strategy):
    name = "TripleScreen"

    def signals(self, df: pd.DataFrame, long_ema: int = 200,
                rsi_os: float = 35, rsi_ob: float = 65) -> SignalResult:
        ema_long = ema(df["close"], long_ema)
        rsi_val  = rsi(df["close"], period=14)

        bull_trend = df["close"] > ema_long
        entries = (bull_trend & (rsi_val < rsi_os)).fillna(False)
        exits   = (rsi_val > rsi_ob).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"long_ema": le, "rsi_os": ro, "rsi_ob": rb}
            for le, ro, rb in itertools.product([100, 200], [30, 35, 40], [60, 65, 70])
        ]


__all__ = [
    "BBRSIcombo",
    "MACDRSIcombo",
    "EMAVolumecombo",
    "SupertrendRSI",
    "DonchianADX",
    "MACrossMACD",
    "TripleScreen",
]
