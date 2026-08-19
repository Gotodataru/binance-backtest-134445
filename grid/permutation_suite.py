"""
Прогоняет permutation test (backtester/permutation.py) на:
  1. Скорректированной топ-15 таблице (по honest all_results.parquet)
  2. HVreversion на IOTAUSDT/LUNCUSDT/BATUSDT 4h (заявлено в отчёте как "ближе к реальному сигналу")
  3. Лучших комбо двух настоящих крипто-стратегий (PostLiquidationBounce, BTCDominanceRegime)
  4. Случайной выборке 25 RSIreversion-комбо с OOS Sharpe > 1 (проверка заявления "845/9600 = реальный эдж")
Печатает и сохраняет results/permutation_results.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.loader import load_ohlcv, attach_funding, attach_dominance, attach_fear_greed, OOS_START, OOS_END
from strategies import ALL_STRATEGIES
from backtester.permutation import permutation_test

STRAT_MAP = {s.name: s for s in ALL_STRATEGIES}
CRYPTO_NEEDS_ATTACH = {"FundingReversion", "FundingExtreme", "BTCDominanceRegime", "FearGreed"}


def clean_params(row: pd.Series) -> dict:
    params = {}
    for c in row.index:
        if not c.startswith("p_"):
            continue
        v = row[c]
        if pd.isna(v):
            continue
        k = c[2:]
        if isinstance(v, float) and v == int(v) and k != "macd_signal_confirm":
            v = int(v)
        if k == "macd_signal_confirm":
            v = bool(v)
        params[k] = v
    return params


def run_one(strategy: str, symbol: str, tf: str, params: dict, n_perm: int = 500) -> dict:
    df = load_ohlcv(symbol, tf, OOS_START, OOS_END)
    if strategy in CRYPTO_NEEDS_ATTACH:
        df = attach_funding(df, symbol)
        df = attach_dominance(df, tf)
        df = attach_fear_greed(df)
    strat = STRAT_MAP[strategy]()
    sig = strat.signals(df, **params)
    res = permutation_test(df["close"], sig.entries, sig.exits, tf, n_perm=n_perm)
    res.update({"strategy": strategy, "symbol": symbol, "timeframe": tf, "params": str(params)})
    return res


def main():
    df = pd.read_parquet("results/all_results.parquet")
    rows_to_test = []

    # 1. Топ-15 (одна лучшая комбинация на стратегию, по честным данным)
    top15 = (
        df[df["oos_n_trades"] >= 10]
        .sort_values("oos_quality", ascending=False)
        .drop_duplicates("strategy")
        .head(15)
    )
    for _, r in top15.iterrows():
        rows_to_test.append((r["strategy"], r["symbol"], r["timeframe"], clean_params(r), "top15"))

    # 2. HVreversion на трёх заявленных символах, 4h
    hv = df[(df["strategy"] == "HVreversion") & (df["timeframe"] == "4h") &
            (df["symbol"].isin(["IOTAUSDT", "LUNCUSDT", "BATUSDT"])) & (df["oos_n_trades"] >= 5)]
    hv_best = hv.sort_values("oos_sharpe", ascending=False).drop_duplicates("symbol")
    for _, r in hv_best.iterrows():
        rows_to_test.append((r["strategy"], r["symbol"], r["timeframe"], clean_params(r), "hvreversion_claim"))

    # 3. Лучшие комбо честных крипто-стратегий
    for strat_name in ["PostLiquidationBounce", "BTCDominanceRegime"]:
        best = (df[(df["strategy"] == strat_name) & (df["oos_n_trades"] >= 10)]
                .sort_values("oos_sharpe", ascending=False).head(3))
        for _, r in best.iterrows():
            rows_to_test.append((r["strategy"], r["symbol"], r["timeframe"], clean_params(r), "crypto_real"))

    # 4. Случайная выборка 25 RSIreversion с OOS Sharpe > 1
    rsi_pool = df[(df["strategy"] == "RSIreversion") & (df["oos_sharpe"] > 1) & (df["oos_n_trades"] >= 10)]
    rsi_sample = rsi_pool.sample(n=min(25, len(rsi_pool)), random_state=7)
    for _, r in rsi_sample.iterrows():
        rows_to_test.append((r["strategy"], r["symbol"], r["timeframe"], clean_params(r), "rsi_845_claim"))

    print(f"Всего комбинаций для permutation-теста: {len(rows_to_test)}")

    results = []
    for i, (strat, sym, tf, params, group) in enumerate(rows_to_test, 1):
        try:
            n_perm = 500 if group != "rsi_845_claim" else 300
            res = run_one(strat, sym, tf, params, n_perm=n_perm)
            res["group"] = group
            results.append(res)
            print(f"[{i}/{len(rows_to_test)}] {group:<18} {strat:<22} {sym:<10} {tf}  "
                  f"Sharpe={res['observed']:.2f}  p={res['p_value']:.3f}  (null mean={res['null_mean']:.2f})")
        except Exception as e:
            print(f"[{i}/{len(rows_to_test)}] {strat} {sym} {tf}: ОШИБКА {e}")

    out = pd.DataFrame(results)
    out.to_csv("results/permutation_results.csv", index=False)
    print(f"\nСохранено: results/permutation_results.csv ({len(out)} строк)")

    print("\n=== Сводка по группам (доля p < 0.05) ===")
    print(out.groupby("group")["p_value"].apply(lambda s: (s < 0.05).mean()))


if __name__ == "__main__":
    main()