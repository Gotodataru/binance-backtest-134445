"""
Скачивает реальные OHLCV для BTCDOMUSDT напрямую с Binance Futures.
BTCUSDT/ETHUSDT/SOLUSDT НЕ качаем — они уже есть в локальной candles.duckdb
(база была пересобрана позже, чем писался PROGRESS.md — там теперь 203 символа,
включая майоры; см. data/loader.py load_ohlcv("BTCUSDT", ...)).
BTCDOMUSDT — фьючерс на индекс доминации BTC, это НАСТОЯЩИЕ данные по доминации,
а не прокси на собственную цену пары. В candles.duckdb его нет.
Сохраняет data/btc/{symbol}_{tf}.parquet
"""
import sys, time
from pathlib import Path
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.loader import IS_START, OOS_END

OUT_DIR = Path(__file__).parent / "btc"
OUT_DIR.mkdir(exist_ok=True)

URL = "https://fapi.binance.com/fapi/v1/klines"
SYMBOLS = ["BTCDOMUSDT"]
INTERVALS = {"1h": "1h", "4h": "4h", "1d": "1d"}

START_MS = int(pd.Timestamp(IS_START, tz="UTC").timestamp() * 1000)
END_MS   = int(pd.Timestamp(OOS_END,  tz="UTC").timestamp() * 1000) + 86_400_000

session = requests.Session()
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "qav", "n_trades", "taker_base", "taker_quote", "ignore"]


def fetch_klines(symbol: str, interval: str, retries: int = 4) -> pd.DataFrame:
    rows = []
    cursor = START_MS
    while cursor < END_MS:
        params = {"symbol": symbol, "interval": interval, "startTime": cursor,
                   "endTime": END_MS, "limit": 1500}
        for attempt in range(retries):
            try:
                r = session.get(URL, params=params, timeout=15)
                if r.status_code in (429, 418):
                    time.sleep(5 * (attempt + 1))
                    continue
                r.raise_for_status()
                data = r.json()
                break
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))
        if not data:
            break
        rows.extend(data)
        last_open = data[-1][0]
        if last_open <= cursor:
            break
        cursor = last_open + 1
        if len(data) < 1500:
            break
        time.sleep(0.08)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows, columns=COLS)
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_localize(None)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    df = df[["datetime", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates("datetime").sort_values("datetime").reset_index(drop=True)
    return df


def main():
    for symbol in SYMBOLS:
        for tf, interval in INTERVALS.items():
            out_path = OUT_DIR / f"{symbol}_{tf}.parquet"
            if out_path.exists():
                print(f"{symbol} {tf}: уже есть, пропуск")
                continue
            df = fetch_klines(symbol, interval)
            if len(df) == 0:
                print(f"{symbol} {tf}: ПУСТО")
                continue
            df.to_parquet(out_path, index=False)
            print(f"{symbol} {tf}: {len(df)} баров, {df['datetime'].min()} -> {df['datetime'].max()}")


if __name__ == "__main__":
    main()