"""
Скачивает полную историю Crypto Fear & Greed Index с alternative.me
(бесплатный публичный API, дневные значения с 2018 года).
Сохраняет data/feargreed.parquet: [date, fng_value(0-100)]
"""
from pathlib import Path
import pandas as pd
import requests

OUT_PATH = Path(__file__).parent / "feargreed.parquet"
URL = "https://api.alternative.me/fng/"


def main():
    r = requests.get(URL, params={"limit": 0, "format": "json"}, timeout=20)
    r.raise_for_status()
    data = r.json()["data"]
    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["timestamp"].astype(int), unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    df["fng_value"] = df["value"].astype(int)
    df = df[["date", "fng_value"]].drop_duplicates("date").sort_values("date").reset_index(drop=True)
    df.to_parquet(OUT_PATH, index=False)
    print(f"Сохранено {len(df)} дневных значений, {df['date'].min()} -> {df['date'].max()}")
    print(df.tail())


if __name__ == "__main__":
    main()