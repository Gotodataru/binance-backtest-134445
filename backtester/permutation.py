"""
Permutation test для одной комбинации strategy×symbol×timeframe.

Идея: если у сигнала нет реального тайминг-эджа, а результат — просто следствие
того, что цена в OOS-окне сильно выросла/упала (тренд), то ЛЮБОЙ сигнал с той же
частотой/длительностью входов на ЭТОЙ ЖЕ цене даст похожий результат.

Метод: циклический сдвиг (circular shift) векторов entries/exits на случайное
число баров. Это сохраняет ровно то же число входов и распределение длительности
удержания позиции, но полностью разрушает связь тайминга сигнала с движением
цены. Прогоняем N_PERM сдвигов, считаем на каждом Sharpe через тот же движок
(те же комиссии/слиппедж), получаем нулевое распределение и эмпирический p-value:

    p = P(Sharpe_random >= Sharpe_observed)

Это НЕ тест на прибыльность цены самой по себе (циклический сдвиг сохраняет
автокорреляцию/тренд цены) — это тест именно на то, важен ли КОНКРЕТНЫЙ тайминг
входа/выхода стратегии, а не только сам факт "мы были в рынке X% времени".
"""
import numpy as np
import pandas as pd

from .engine import run_backtest


def permutation_test(close: pd.Series, entries: pd.Series, exits: pd.Series,
                     timeframe: str = "1h", metric: str = "sharpe",
                     n_perm: int = 500, seed: int = 42) -> dict:
    observed = run_backtest(close, entries, exits, timeframe)
    obs_val = observed.get(metric, float("nan"))

    result = {
        "observed": obs_val,
        "observed_n_trades": observed.get("n_trades", 0),
        "p_value": float("nan"),
        "n_perm_valid": 0,
        "null_mean": float("nan"),
        "null_std": float("nan"),
    }
    if obs_val is None or (isinstance(obs_val, float) and np.isnan(obs_val)):
        return result

    n = len(close)
    if n < 10:
        return result

    rng = np.random.default_rng(seed)
    ent = entries.fillna(False).to_numpy()
    ex  = exits.fillna(False).to_numpy()
    idx = close.index

    null_vals = []
    shifts = rng.integers(1, n - 1, size=n_perm)
    for shift in shifts:
        ent_shift = np.roll(ent, shift)
        ex_shift  = np.roll(ex, shift)
        r = run_backtest(
            close,
            pd.Series(ent_shift, index=idx),
            pd.Series(ex_shift, index=idx),
            timeframe,
        )
        v = r.get(metric, float("nan"))
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            null_vals.append(v)

    if not null_vals:
        return result

    null_vals = np.array(null_vals, dtype=float)
    p = (np.sum(null_vals >= obs_val) + 1) / (len(null_vals) + 1)
    result.update({
        "p_value": float(p),
        "n_perm_valid": len(null_vals),
        "null_mean": float(null_vals.mean()),
        "null_std": float(null_vals.std()),
    })
    return result