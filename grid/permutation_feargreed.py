"""
Дополнение к permutation_suite.py: FearGreed на реальных данных не тестировался
(появился только после переписывания crypto.py на настоящие внешние данные).
Сигнал общий для всех монет на одном ТФ (макро-фильтр), поэтому тестируем
по 2 разных символа на каждый из 3 таймфреймов -- 6 прогонов.
Дописывает в существующий results/permutation_results.csv (group=feargreed_claim).
"""
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from grid.permutation_suite import run_one, clean_params

df = pd.read_parquet("results/all_results.parquet")
rows_to_test = []
for tf in ["1h", "4h", "1d"]:
    pool = df[(df["strategy"] == "FearGreed") & (df["timeframe"] == tf) & (df["oos_n_trades"] >= 5)]
    best2 = pool.sort_values("oos_sharpe", ascending=False).drop_duplicates("symbol").head(2)
    for _, r in best2.iterrows():
        rows_to_test.append((r["strategy"], r["symbol"], r["timeframe"], clean_params(r)))

print(f"FearGreed комбинаций для теста: {len(rows_to_test)}")
results = []
for i, (strat, sym, tf, params) in enumerate(rows_to_test, 1):
    res = run_one(strat, sym, tf, params, n_perm=500)
    res.update({"strategy": strat, "symbol": sym, "timeframe": tf, "params": str(params), "group": "feargreed_claim"})
    results.append(res)
    print(f"[{i}/{len(rows_to_test)}] {strat} {sym} {tf}  Sharpe={res['observed']:.2f}  "
          f"p={res['p_value']:.3f}  null_mean={res['null_mean']:.2f}")

existing = pd.read_csv("results/permutation_results.csv")
existing = existing[existing["group"] != "feargreed_claim"]
out = pd.concat([existing, pd.DataFrame(results)], ignore_index=True)
out.to_csv("results/permutation_results.csv", index=False)
print(f"\nСохранено: results/permutation_results.csv ({len(out)} строк всего)")