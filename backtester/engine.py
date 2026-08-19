"""
Движок бэктеста на vectorbt 1.0.0.
"""
import numpy as np
import pandas as pd
import vectorbt as vbt

from .metrics import compute_all, periods_per_year_for_tf
from .quality_score import quality_score

INIT_CASH = 10_000.0
FEES      = 0.0004   # 0.04% taker Binance
SLIPPAGE  = 0.0001

# freq строка для vectorbt (annualization)
VBT_FREQ = {"1h": "1h", "4h": "4h", "1d": "1d"}


MIN_TRADES = 5  # ниже этого числа сделок метрики статистически не значат ничего


def run_backtest(close: pd.Series, entries: pd.Series, exits: pd.Series,
                 timeframe: str = "1h") -> dict:
    if entries.sum() == 0:
        return _empty_result(n_trades=0)
    try:
        pf = vbt.Portfolio.from_signals(
            close=close,
            entries=entries.fillna(False),
            exits=exits.fillna(False),
            init_cash=INIT_CASH,
            fees=FEES,
            slippage=SLIPPAGE,
            freq=VBT_FREQ.get(timeframe, "1h"),
        )
        n_trades = int(pf.trades.count())
        if n_trades < MIN_TRADES:
            # Реальных сделок было n_trades (может быть 1-4) — сохраняем это число,
            # но метрики (Sharpe/CAGR/...) не считаем: на таком n они бессмысленны.
            # NaN, а не -100%: "недостаточно сделок" != "стратегия слила депозит".
            return _empty_result(n_trades=n_trades)

        equity = pf.value()
        trade_returns = pd.Series(pf.trades.returns.values)
        metrics = compute_all(equity, trade_returns, n_trades, timeframe)
        metrics["quality"] = quality_score(
            metrics["sharpe"], metrics["cagr"],
            metrics["max_dd"], metrics["equity_r2"], n_trades,
        )
        return metrics
    except Exception:
        return _empty_result(n_trades=0)


def _empty_result(n_trades: int = 0) -> dict:
    nan = float("nan")
    return {
        "sharpe": nan, "sortino": nan, "max_dd": nan,
        "cagr": nan, "total_return": nan,
        "win_rate": nan, "profit_factor": nan,
        "calmar": nan, "equity_r2": nan,
        "n_trades": n_trades, "quality": nan,
    }
