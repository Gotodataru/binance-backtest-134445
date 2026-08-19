"""
Пересчёт 6 крипто-стратегий (FundingReversion, FundingExtreme, BTCDominanceRegime,
WeekendEffect, FearGreed, PostLiquidationBounce) на РЕАЛЬНЫХ данных
(funding rate, BTCDOMUSDT, Fear&Greed Index) вместо старых self-close/RSI прокси.

Не трогает остальные 42 стратегии — они не переигрываются.
Результат сохраняется отдельно в results/crypto_results.parquet,
слияние со старым all_results.parquet — отдельным скриптом (merge_crypto_results.py),
чтобы можно было проверить новые числа до того, как они заменят старые.
"""
import sys, time, warnings
from pathlib import Path
import pandas as pd
from tqdm import tqdm

warnings.filterwarnings('ignore', category=FutureWarning)
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.loader import (
    load_ohlcv, attach_funding, attach_dominance, attach_fear_greed,
    ALL_SYMBOLS, IS_START, IS_END, OOS_START, OOS_END,
)
from backtester.engine import run_backtest
from strategies.crypto import (
    FundingReversion, FundingExtreme, BTCDominanceRegime,
    WeekendEffect, FearGreed, PostLiquidationBounce,
)

CRYPTO_STRATEGIES = [
    FundingReversion, FundingExtreme, BTCDominanceRegime,
    WeekendEffect, FearGreed, PostLiquidationBounce,
]
TIMEFRAMES = ["1h", "4h", "1d"]
OUT_PATH = Path(__file__).parent.parent / "results" / "crypto_results.parquet"


def enrich(df: pd.DataFrame, symbol: str, tf: str) -> pd.DataFrame:
    df = attach_funding(df, symbol)
    df = attach_dominance(df, tf)
    df = attach_fear_greed(df)
    return df


def process_symbol(sym: str) -> list[dict]:
    rows = []
    for tf in TIMEFRAMES:
        try:
            df_is  = load_ohlcv(sym, tf, IS_START,  IS_END)
            df_oos = load_ohlcv(sym, tf, OOS_START, OOS_END)
        except Exception:
            continue
        if len(df_is) <= 200 or len(df_oos) <= 100:
            continue

        df_is  = enrich(df_is,  sym, tf)
        df_oos = enrich(df_oos, sym, tf)

        for strat_cls in CRYPTO_STRATEGIES:
            strat = strat_cls()
            for params in strat.param_grid():
                try:
                    sig_is  = strat.signals(df_is,  **params)
                    sig_oos = strat.signals(df_oos, **params)
                    r_is  = run_backtest(df_is["close"],  sig_is.entries,  sig_is.exits,  tf)
                    r_oos = run_backtest(df_oos["close"], sig_oos.entries, sig_oos.exits, tf)
                    row = {
                        "strategy": strat.name, "symbol": sym, "timeframe": tf,
                        **{f"is_{k}":  v for k, v in r_is.items()},
                        **{f"oos_{k}": v for k, v in r_oos.items()},
                    }
                    for k, v in params.items():
                        row[f"p_{k}"] = v
                    rows.append(row)
                except Exception as e:
                    print(f"  {strat.name} {sym} {tf} {params}: ошибка {e}")
    return rows


def main():
    total_params = sum(len(list(s().param_grid())) for s in CRYPTO_STRATEGIES)
    print(f"6 крипто-стратегий, {total_params} комбинаций параметров x {len(ALL_SYMBOLS)} символов x {len(TIMEFRAMES)} tf")
    print(f"= {total_params * len(ALL_SYMBOLS) * len(TIMEFRAMES):,} прогонов (IS+OOS)")

    all_rows = []
    t0 = time.time()
    for sym in tqdm(ALL_SYMBOLS, desc="Символы"):
        all_rows.extend(process_symbol(sym))

    df = pd.DataFrame(all_rows)
    OUT_PATH.parent.mkdir(exist_ok=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"\nГотово за {(time.time()-t0)/60:.1f} мин: {len(df):,} строк -> {OUT_PATH}")
    print(df.groupby("strategy").size())


if __name__ == "__main__":
    main()