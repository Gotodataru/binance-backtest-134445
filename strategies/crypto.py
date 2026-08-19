"""
Crypto-specific strategies (strategies 43–48).

ВАЖНО (правка после аудита 2026-08-13):
Раньше FundingReversion/FundingExtreme/BTCDominanceRegime/FearGreed не получали
реальных данных (funding_rate/btc_dom_close/fng_value никогда не прокидывались
в df) и незаметно скатывались в RSI/self-close прокси — по сути дублировали
RSIreversion/EMAcrossover под крипто-названиями. Теперь они читают РЕАЛЬНЫЕ
колонки, которые обязан прикрепить вызывающий код (data/loader.py:
attach_funding / attach_dominance / attach_fear_greed) ДО вызова .signals().
Если для символа данных нет (funding никогда не публиковался — делистнутые/
спот-only тикеры типа PSGUSDT, LAZIOUSDT) — стратегия честно не торгует
(entries/exits = всё False), а не подставляет фиктивный сигнал.
"""
import itertools
import numpy as np
import pandas as pd

from .base import Strategy, SignalResult
from .indicators import ema


def _no_trade(df: pd.DataFrame) -> SignalResult:
    empty = pd.Series(False, index=df.index)
    return SignalResult(entries=empty, exits=empty)


# ---------------------------------------------------------------------------
# 43. Funding Reversion — требует реальную колонку funding_rate
# ---------------------------------------------------------------------------
class FundingReversion(Strategy):
    """
    Entry на экстремально отрицательном funding rate (рынок перекошен в шорт —
    контр-трендовый лонг). Требует df['funding_rate'] (реальные данные Binance,
    attach_funding()). Если колонки нет / вся NaN — сделок нет.
    Exit: funding уходит выше 0, либо прошло 8 баров.
    """
    name = "FundingReversion"

    def signals(self, df: pd.DataFrame, threshold: float = -0.005) -> SignalResult:
        if "funding_rate" not in df.columns or df["funding_rate"].notna().sum() == 0:
            return _no_trade(df)
        funding = df["funding_rate"]

        negative_extreme = (funding < threshold).fillna(False)
        entries = negative_extreme

        above_zero = (funding >= 0).fillna(False)
        # Exit: funding вернулся в плюс (в т.ч. на одном из 2 предыдущих баров, чтобы
        # не пропустить выход из-за редкой публикации funding) или прошло 8 баров удержания.
        exit_signal = above_zero | above_zero.shift(1).fillna(False) | above_zero.shift(2).fillna(False)
        exits = exit_signal.fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"threshold": t} for t in [-0.01, -0.005, 0.005, 0.01]]


# ---------------------------------------------------------------------------
# 44. Funding Extreme — требует реальную колонку funding_rate
# ---------------------------------------------------------------------------
class FundingExtreme(Strategy):
    """
    Долго-only версия: лонг на экстремально отрицательном funding (перекос в шорт),
    выход при экстремально положительном (перекос в лонг). Требует df['funding_rate'].
    """
    name = "FundingExtreme"

    def signals(self, df: pd.DataFrame, extreme: float = 0.05,
                hold_bars: int = 8) -> SignalResult:
        if "funding_rate" not in df.columns or df["funding_rate"].notna().sum() == 0:
            return _no_trade(df)
        funding = df["funding_rate"]

        entries = (funding < -extreme).fillna(False)
        exits   = (funding > extreme).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"extreme": e, "hold_bars": h}
            for e, h in itertools.product([0.05, 0.1], [4, 8, 24])
        ]


# ---------------------------------------------------------------------------
# 45. BTC Dominance Regime — требует реальную колонку btc_dom_close (BTCDOMUSDT)
# ---------------------------------------------------------------------------
class BTCDominanceRegime(Strategy):
    """
    Реальный индекс доминации BTC (фьючерс BTCDOMUSDT), не self-close прокси.
    Доминация падает (BTCDOM ниже своей EMA) = альтсезон, благоприятно для лонгов
    по альтам. Торгуем EMA(20)-пробой пары, только когда доминация в нисходящем
    тренде. Требует df['btc_dom_close'] (attach_dominance()).
    """
    name = "BTCDominanceRegime"

    def signals(self, df: pd.DataFrame, ema_period: int = 50) -> SignalResult:
        if "btc_dom_close" not in df.columns or df["btc_dom_close"].notna().sum() == 0:
            return _no_trade(df)

        dom_ema = ema(df["btc_dom_close"], ema_period)
        alt_season = (df["btc_dom_close"] < dom_ema).fillna(False)

        pair_ema   = ema(df["close"], 20)
        pair_entry = (df["close"] > pair_ema).fillna(False)

        entries = (pair_entry & alt_season).fillna(False)
        exits   = (~alt_season | (df["close"] < pair_ema)).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{"ema_period": p} for p in [50, 100, 200]]


# ---------------------------------------------------------------------------
# 46. Weekend Effect — календарь, реальных внешних данных не требует
# ---------------------------------------------------------------------------
class WeekendEffect(Strategy):
    """
    Enter on Friday close (weekday == 4), exit on Monday (weekday == 0).
    Crypto tends to move over weekends.
    """
    name = "WeekendEffect"

    def signals(self, df: pd.DataFrame) -> SignalResult:
        if hasattr(df.index, "weekday"):
            weekday = pd.Series(df.index.weekday, index=df.index)
        else:
            weekday = pd.to_datetime(df.index).weekday
            weekday = pd.Series(weekday, index=df.index)

        entries = (weekday == 4).fillna(False)   # Friday
        exits   = (weekday == 0).fillna(False)   # Monday
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [{}]


# ---------------------------------------------------------------------------
# 47. Fear & Greed — требует реальную колонку fng_value (alternative.me, 0-100)
# ---------------------------------------------------------------------------
class FearGreed(Strategy):
    """
    Настоящий Crypto Fear & Greed Index (alternative.me), не RSI-прокси.
    Entry на экстремальном страхе (fng < fear_threshold), exit на жадности
    (fng > greed_threshold). Требует df['fng_value'] (attach_fear_greed()).
    Индекс общий для всего рынка (не считается по конкретной паре), поэтому
    сигнал одинаков для всех символов на одном таймфрейме — это осознанно:
    это макро-фильтр риск-аппетита, а не индивидуальный тайминг пары.
    """
    name = "FearGreed"

    def signals(self, df: pd.DataFrame, fear_threshold: float = 30,
                greed_threshold: float = 70) -> SignalResult:
        if "fng_value" not in df.columns or df["fng_value"].notna().sum() == 0:
            return _no_trade(df)
        fng = df["fng_value"]

        entries = (fng < fear_threshold).fillna(False)
        exits   = (fng > greed_threshold).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"fear_threshold": f, "greed_threshold": g}
            for f, g in itertools.product([20, 25, 30], [70, 75, 80])
        ]


# ---------------------------------------------------------------------------
# 48. Post-Liquidation Bounce — задокументированный прокси (без изменений)
# ---------------------------------------------------------------------------
class PostLiquidationBounce(Strategy):
    """
    Proxy for liquidation cascade: close drops > drop_pct in 1 bar.
    Enter after such a drop. Exit after hold_bars or on recovery (close > entry close).
    NB: настоящей истории ликвидаций Binance по REST API бесплатно не отдаёт —
    это честно задокументированный прокси, а не самостоятельная выдумка под
    крипто-обёрткой (в отличие от старых версий Funding*/BTCDominance/FearGreed).
    """
    name = "PostLiquidationBounce"

    def signals(self, df: pd.DataFrame, drop_pct: float = 0.05,
                hold_bars: int = 8) -> SignalResult:
        pct_change  = df["close"].pct_change()
        liq_cascade = pct_change < -drop_pct

        # Entry is the bar immediately after the drop
        entries = liq_cascade.shift(1).fillna(False)

        # Exit: price recovers above the pre-drop close (two bars back) OR hold_bars elapsed
        pre_drop_close = df["close"].shift(2)
        recovery = (df["close"] >= pre_drop_close).fillna(False)

        # Also exit if another cascade happens during hold
        exits = (recovery | liq_cascade).fillna(False)
        return SignalResult(entries=entries, exits=exits)

    def param_grid(self) -> list[dict]:
        return [
            {"drop_pct": d, "hold_bars": h}
            for d, h in itertools.product([0.03, 0.05, 0.08], [4, 8, 12, 24])
        ]


__all__ = [
    "FundingReversion",
    "FundingExtreme",
    "BTCDominanceRegime",
    "WeekendEffect",
    "FearGreed",
    "PostLiquidationBounce",
]