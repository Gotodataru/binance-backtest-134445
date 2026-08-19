"""
Метрики для оценки торговых стратегий.
"""
import numpy as np
import pandas as pd


TRADING_DAYS_YEAR = 365  # крипта торгуется 24/7


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 8760) -> float:
    """Annualized Sharpe Ratio (rf=0)."""
    if returns.std() == 0:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, periods_per_year: int = 8760) -> float:
    """Sortino Ratio (только downside volatility)."""
    downside = returns[returns < 0]
    if len(downside) == 0 or downside.std() == 0:
        return 0.0
    return float(returns.mean() / downside.std() * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    """Max Drawdown в процентах (отрицательное число)."""
    roll_max = equity.cummax()
    dd = (equity - roll_max) / roll_max
    return float(dd.min() * 100)


def cagr(equity: pd.Series, periods_per_year: int = 8760) -> float:
    """CAGR в процентах."""
    if len(equity) < 2 or equity.iloc[0] == 0:
        return 0.0
    n_years = len(equity) / periods_per_year
    if n_years <= 0:
        return 0.0
    total_return = equity.iloc[-1] / equity.iloc[0]
    if total_return <= 0:
        return -100.0
    return float((total_return ** (1 / n_years) - 1) * 100)


def total_return(equity: pd.Series) -> float:
    """Итоговая доходность в процентах."""
    if equity.iloc[0] == 0:
        return 0.0
    return float((equity.iloc[-1] / equity.iloc[0] - 1) * 100)


def win_rate(trade_returns: pd.Series) -> float:
    """Win rate в процентах."""
    if len(trade_returns) == 0:
        return 0.0
    return float((trade_returns > 0).mean() * 100)


def profit_factor(trade_returns: pd.Series) -> float:
    """Profit Factor = gross_profit / gross_loss."""
    gross_profit = trade_returns[trade_returns > 0].sum()
    gross_loss   = abs(trade_returns[trade_returns < 0].sum())
    if gross_loss == 0:
        return 999.0 if gross_profit > 0 else 0.0
    return float(gross_profit / gross_loss)


def calmar_ratio(equity: pd.Series, periods_per_year: int = 8760) -> float:
    """Calmar = CAGR / |MaxDrawdown|."""
    c = cagr(equity, periods_per_year)
    dd = abs(max_drawdown(equity))
    if dd == 0:
        return 0.0
    return float(c / dd)


def equity_r2(equity: pd.Series) -> float:
    """R² equity curve (прямолинейность роста, 0-1)."""
    if len(equity) < 3:
        return 0.0
    x = np.arange(len(equity))
    y = equity.values
    coeffs = np.polyfit(x, y, 1)
    y_hat = np.polyval(coeffs, x)
    ss_res = ((y - y_hat) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    if ss_tot == 0:
        return 0.0
    return float(max(0.0, 1 - ss_res / ss_tot))


def periods_per_year_for_tf(timeframe: str) -> int:
    return {"1h": 8760, "4h": 2190, "1d": 365}.get(timeframe, 8760)


def compute_all(equity: pd.Series, trade_returns: pd.Series,
                n_trades: int, timeframe: str = "1h") -> dict:
    """Считает все метрики разом."""
    ppy = periods_per_year_for_tf(timeframe)
    bar_returns = equity.pct_change().dropna()

    return {
        "sharpe":        round(sharpe_ratio(bar_returns, ppy), 4),
        "sortino":       round(sortino_ratio(bar_returns, ppy), 4),
        "max_dd":        round(max_drawdown(equity), 2),
        "cagr":          round(cagr(equity, ppy), 2),
        "total_return":  round(total_return(equity), 2),
        "win_rate":      round(win_rate(trade_returns), 2),
        "profit_factor": round(profit_factor(trade_returns), 4),
        "calmar":        round(calmar_ratio(equity, ppy), 4),
        "equity_r2":     round(equity_r2(equity), 4),
        "n_trades":      n_trades,
    }
