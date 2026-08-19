"""
Grid runner — прогон всех стратегий × пар × параметров.
Параллелизация по символам через ProcessPoolExecutor.
Checkpoint каждые 500 результатов.
"""
import sys, time, warnings
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

warnings.filterwarnings('ignore', category=FutureWarning)

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.loader   import load_ohlcv, ALL_SYMBOLS, IS_START, IS_END, OOS_START, OOS_END
from backtester.engine import run_backtest
from strategies    import ALL_STRATEGIES

RESULTS_DIR  = Path(__file__).parent.parent / "results"
CHECKPOINT_F = RESULTS_DIR / "checkpoint.parquet"
RESULTS_FILE = RESULTS_DIR / "all_results.parquet"
TIMEFRAMES   = ["1h", "4h", "1d"]
RESULTS_DIR.mkdir(exist_ok=True)


def _worker_sym(args):
    """Обрабатывает один символ в дочернем процессе."""
    import warnings, sys
    from pathlib import Path
    warnings.filterwarnings('ignore', category=FutureWarning)
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from data.loader import load_ohlcv, IS_START, IS_END, OOS_START, OOS_END
    from backtester.engine import run_backtest
    from strategies import ALL_STRATEGIES

    sym, timeframes, strategy_names, done_keys = args
    strat_map = {cls.name: cls for cls in ALL_STRATEGIES}
    strategies = [strat_map[n] for n in strategy_names if n in strat_map]

    data_cache = {}
    for tf in timeframes:
        try:
            df_is  = load_ohlcv(sym, tf, IS_START,  IS_END)
            df_oos = load_ohlcv(sym, tf, OOS_START, OOS_END)
            if len(df_is) > 200 and len(df_oos) > 100:
                data_cache[tf] = (df_is, df_oos)
        except Exception:
            pass

    rows = []
    if not data_cache:
        return rows

    for strat_cls in strategies:
        strat = strat_cls()
        for params in strat.param_grid():
            for tf, (df_is, df_oos) in data_cache.items():
                param_key = tuple(params[k] for k in sorted(params))
                key = (strat.name, sym, tf, param_key)
                if key in done_keys:
                    continue
                try:
                    sig_is  = strat.signals(df_is,  **params)
                    sig_oos = strat.signals(df_oos, **params)
                    r_is  = run_backtest(df_is["close"],  sig_is.entries,  sig_is.exits,  tf)
                    r_oos = run_backtest(df_oos["close"], sig_oos.entries, sig_oos.exits, tf)
                    row = {
                        "strategy":  strat.name,
                        "symbol":    sym,
                        "timeframe": tf,
                        **{f"is_{k}":  v for k, v in r_is.items()},
                        **{f"oos_{k}": v for k, v in r_oos.items()},
                    }
                    for k, v in params.items():
                        row[f"p_{k}"] = v
                    rows.append(row)
                except Exception:
                    pass
    return rows


def _append_checkpoint(new_rows: list):
    """Дописывает новые строки к checkpoint файлу."""
    new_df = pd.DataFrame(new_rows)
    if CHECKPOINT_F.exists():
        existing = pd.read_parquet(CHECKPOINT_F)
        pd.concat([existing, new_df], ignore_index=True).to_parquet(CHECKPOINT_F, index=False)
    else:
        new_df.to_parquet(CHECKPOINT_F, index=False)


def run_all(symbols=None, timeframes=None, strategies=None, resume=True, workers=1):
    symbols    = symbols    or ALL_SYMBOLS
    timeframes = timeframes or TIMEFRAMES
    strategies = strategies or ALL_STRATEGIES

    # Загружаем checkpoint
    done_keys = set()
    if resume and CHECKPOINT_F.exists():
        df_cp = pd.read_parquet(CHECKPOINT_F)
        p_cols = [c for c in df_cp.columns if c.startswith("p_")]
        for _, row in df_cp.iterrows():
            param_key = tuple(row[c] for c in sorted(p_cols) if c in row.index)
            done_keys.add((row["strategy"], row["symbol"], row["timeframe"], param_key))
        print(f"Checkpoint: {len(done_keys):,} уже готово")

    total_jobs = sum(len(list(s().param_grid())) for s in strategies) * len(symbols) * len(timeframes)
    print(f"Всего комбинаций: {total_jobs:,}")
    print(f"Символов: {len(symbols)} | Таймфреймов: {len(timeframes)} | Стратегий: {len(strategies)} | Воркеры: {workers}")

    strategy_names = [s.name for s in strategies]

    # done_keys разбиваем по символам — меньше данных передаётся в каждый воркер
    sym_done = {}
    for key in done_keys:
        sym_done.setdefault(key[1], set()).add(key)

    jobs = [
        (sym, timeframes, strategy_names, sym_done.get(sym, set()))
        for sym in symbols
    ]

    batch = []
    done_count = len(done_keys)
    t_start = time.time()
    pbar = tqdm(total=total_jobs, initial=done_count, desc="Backtesting", unit="combo")

    def handle_sym_result(sym, rows):
        nonlocal batch, done_count
        n_skip = len(sym_done.get(sym, set()))
        batch.extend(rows)
        pbar.update(len(rows) + n_skip)
        done_count += len(rows) + n_skip
        if len(batch) >= 500:
            _append_checkpoint(batch)
            batch.clear()
        elapsed = time.time() - t_start
        rate = done_count / elapsed if elapsed > 0 else 0
        eta = (total_jobs - done_count) / rate / 60 if rate > 0 else 0
        pbar.set_postfix(rate=f"{rate:.0f}/s", eta=f"{eta:.0f}min")

    if workers == 1:
        for job in jobs:
            handle_sym_result(job[0], _worker_sym(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_worker_sym, job): job[0] for job in jobs}
            for future in as_completed(futures):
                sym = futures[future]
                try:
                    rows = future.result()
                except Exception as e:
                    print(f"\nОшибка {sym}: {e}")
                    rows = []
                handle_sym_result(sym, rows)

    pbar.close()

    if batch:
        _append_checkpoint(batch)

    final = pd.read_parquet(CHECKPOINT_F) if CHECKPOINT_F.exists() else pd.DataFrame()
    final.to_parquet(RESULTS_FILE, index=False)
    print(f"\nГотово! {len(final):,} результатов -> {RESULTS_FILE}")
    return final


def count_combinations(symbols=None, timeframes=None, strategies=None):
    symbols    = symbols    or ALL_SYMBOLS
    timeframes = timeframes or TIMEFRAMES
    strategies = strategies or ALL_STRATEGIES

    by_strategy = {}
    for strat_cls in strategies:
        n_params = len(list(strat_cls().param_grid()))
        n = n_params * len(symbols) * len(timeframes)
        by_strategy[strat_cls.name] = n

    print(f"{'Стратегия':<30} {'Комбинаций':>12}")
    print("-" * 44)
    for name, n in sorted(by_strategy.items(), key=lambda x: -x[1]):
        print(f"{name:<30} {n:>12,}")
    print("-" * 44)
    total = sum(by_strategy.values())
    print(f"{'ИТОГО':<30} {total:>12,}")
    return total


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--count",   action="store_true", help="Только подсчёт")
    parser.add_argument("--symbols", type=int, default=None, help="Первые N символов")
    parser.add_argument("--tfs",     nargs="+", default=None, help="Таймфреймы")
    parser.add_argument("--workers", type=int, default=1, help="Кол-во параллельных процессов")
    args = parser.parse_args()

    if args.count:
        count_combinations()
    else:
        syms = ALL_SYMBOLS[:args.symbols] if args.symbols else None
        run_all(symbols=syms, timeframes=args.tfs, workers=args.workers)
