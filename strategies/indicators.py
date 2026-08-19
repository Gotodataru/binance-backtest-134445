"""
Базовые индикаторы через библиотеку ta.
Все функции принимают pd.Series, возвращают pd.Series.
"""
import pandas as pd
import numpy as np
import ta


def ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False).mean()


def sma(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    return ta.momentum.RSIIndicator(close, window=period).rsi()


def macd(close: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9):
    m = ta.trend.MACD(close, window_fast=fast, window_slow=slow,
                      window_sign=signal)
    return m.macd(), m.macd_signal(), m.macd_diff()


def bollinger(close: pd.Series, period: int = 20, std: float = 2.0):
    b = ta.volatility.BollingerBands(close, window=period, window_dev=std)
    return b.bollinger_hband(), b.bollinger_mavg(), b.bollinger_lband()


def atr(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = 14) -> pd.Series:
    return ta.volatility.AverageTrueRange(high, low, close, window=period).average_true_range()


def stochastic(high: pd.Series, low: pd.Series, close: pd.Series,
               k: int = 14, d: int = 3):
    s = ta.momentum.StochasticOscillator(high, low, close,
                                          window=k, smooth_window=d)
    return s.stoch(), s.stoch_signal()


def cci(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = 20) -> pd.Series:
    return ta.trend.CCIIndicator(high, low, close, window=period).cci()


def adx(high: pd.Series, low: pd.Series, close: pd.Series,
        period: int = 14) -> pd.Series:
    return ta.trend.ADXIndicator(high, low, close, window=period).adx()


def williams_r(high: pd.Series, low: pd.Series, close: pd.Series,
               period: int = 14) -> pd.Series:
    return ta.momentum.WilliamsRIndicator(high, low, close,
                                          lbp=period).williams_r()


def roc(close: pd.Series, period: int = 10) -> pd.Series:
    return ta.momentum.ROCIndicator(close, window=period).roc()


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    return ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()


def cmf(high: pd.Series, low: pd.Series, close: pd.Series,
        volume: pd.Series, period: int = 20) -> pd.Series:
    return ta.volume.ChaikinMoneyFlowIndicator(
        high, low, close, volume, window=period).chaikin_money_flow()


def keltner(high: pd.Series, low: pd.Series, close: pd.Series,
            period: int = 20, mult: float = 2.0):
    k = ta.volatility.KeltnerChannel(high, low, close, window=period,
                                      window_atr=10)
    return k.keltner_channel_hband(), k.keltner_channel_mband(), k.keltner_channel_lband()


def donchian(high: pd.Series, low: pd.Series, period: int = 20):
    d = ta.volatility.DonchianChannel(high, low, high, window=period)
    return d.donchian_channel_hband(), d.donchian_channel_lband()


def vwap_approx(high: pd.Series, low: pd.Series, close: pd.Series,
                volume: pd.Series) -> pd.Series:
    """Приближённый VWAP (rolling 20 баров)."""
    typical = (high + low + close) / 3
    return (typical * volume).rolling(20).sum() / volume.rolling(20).sum()


def zscore(close: pd.Series, window: int = 20) -> pd.Series:
    m = close.rolling(window).mean()
    s = close.rolling(window).std()
    return (close - m) / s.replace(0, np.nan)


def hull_ma(close: pd.Series, period: int = 20) -> pd.Series:
    half = max(1, period // 2)
    sqrt_p = max(1, int(np.sqrt(period)))
    wma_half = close.ewm(span=half, adjust=False).mean()
    wma_full = close.ewm(span=period, adjust=False).mean()
    raw = 2 * wma_half - wma_full
    return raw.ewm(span=sqrt_p, adjust=False).mean()


def supertrend(high: pd.Series, low: pd.Series, close: pd.Series,
               period: int = 10, mult: float = 3.0) -> pd.Series:
    """Возвращает Series: +1 uptrend, -1 downtrend."""
    _atr = atr(high, low, close, period)
    hl2 = (high + low) / 2
    upper_arr = (hl2 + mult * _atr).values
    lower_arr = (hl2 - mult * _atr).values
    close_arr = close.values
    trend = np.ones(len(close), dtype=np.int8)
    for i in range(1, len(close)):
        if close_arr[i] > upper_arr[i - 1]:
            trend[i] = 1
        elif close_arr[i] < lower_arr[i - 1]:
            trend[i] = -1
        else:
            trend[i] = trend[i - 1]
    return pd.Series(trend, index=close.index)


def bb_width(close: pd.Series, period: int = 20, std: float = 2.0) -> pd.Series:
    upper, mid, lower = bollinger(close, period, std)
    return (upper - lower) / mid.replace(0, np.nan)


def hv(close: pd.Series, period: int = 20) -> pd.Series:
    """Historical Volatility (annualized)."""
    return close.pct_change().rolling(period).std() * np.sqrt(365 * 24)
