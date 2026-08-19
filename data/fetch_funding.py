"""
Скачивает реальную историю funding rate с Binance Futures для всех символов.
GET /fapi/v1/fundingRate, пагинация по startTime, лимит 1000/запрос.
Сохраняет data/funding/{symbol}_funding.parquet: [funding_time(UTC, tz-naive), funding_rate(float)]
"""
import sys, time
from pathlib import Path
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.loader import ALL_SYMBOLS, IS_START, OOS_END

OUT_DIR = Path(__file__).parent / "funding"
OUT_DIR.mkdir(exist_ok=True)

URL = "https://fapi.binance.com/fapi/v1/fundingRate"
START_MS = int(pd.Timestamp(IS_START, tz="UTC").timestamp() * 1000)
END_MS   = int(pd.Timestamp(OOS_END,  tz="UTC").timestamp() * 1000) + 86_400_000

session = requests.Session()


def fetch_symbol(symbol: str, retries: int = 4) -> pd.DataFrame:
    rows = []
    cursor = START_MS
    while cursor < END_MS:
        params = {"symbol": symbol, "startTime": cursor, "endTime": END_MS, "limit": 1000}
        for attempt in range(retries):
            try:
                r = session.get(URL, params=params, timeout=15)
                if r.status_code == 429 or r.status_code == 418:
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                break
            except Exception as e:
                if attempt == retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))
        if not data:
            break
        rows.extend(data)
        last_time = data[-1]["fundingTime"]
        if last_time <= cursor:
            break
        cursor = last_time + 1
        if len(data) < 1000:
            break
        time.sleep(0.08)

    if not rows:
        return pd.DataFrame(columns=["funding_time", "funding_rate"])

    df = pd.DataFrame(rows)
    df["funding_time"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True).dt.tz_localize(None)
    df["funding_rate"] = df["fundingRate"].astype(float)
    df = df[["funding_time", "funding_rate"]].drop_duplicates("funding_time").sort_values("funding_time")
    return df.reset_index(drop=True)


def main():
    ok, empty, failed = 0, 0, []
    for i, sym in enumerate(ALL_SYMBOLS, 1):
        out_path = OUT_DIR / f"{sym}_funding.parquet"
        if out_path.exists():
            ok += 1
            continue
        try:
            df = fetch_symbol(sym)
            if len(df) == 0:
                empty += 1
                print(f"[{i}/{len(ALL_SYMBOLS)}] {sym}: ПУСТО (нет funding истории)")
                continue
            df.to_parquet(out_path, index=False)
            ok += 1
            print(f"[{i}/{len(ALL_SYMBOLS)}] {sym}: {len(df)} записей, "
                  f"{df['funding_time'].min()} -> {df['funding_time'].max()}")
        except Exception as e:
            failed.append(sym)
            print(f"[{i}/{len(ALL_SYMBOLS)}] {sym}: ОШИБКА {e}")
        time.sleep(0.1)

    print(f"\nГотово: {ok} ok, {empty} пустых, {len(failed)} ошибок")
    if failed:
        print("Не скачались:", failed)


if __name__ == "__main__":
    main()