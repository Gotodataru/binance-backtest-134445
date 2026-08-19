"""
Загрузчик данных из DuckDB (BIGdatabaseBinance).
Ресэмплирует 1m свечи в нужный таймфрейм.
"""
import os
import pandas as pd
import duckdb
from pathlib import Path

DB_PATH = Path(os.getenv("CANDLES_DB", "D:/algotrade2/BIGdatabaseBinance/candles.duckdb"))

TIMEFRAME_MAP = {
    "1h":  "1 hour",
    "4h":  "4 hours",
    "1d":  "1 day",
}

# 84 пары с полной 3-летней историей (2023-2025)
ALL_SYMBOLS = [
    'AAVEUSDT','ADXUSDT','AIUSDT','ALTUSDT','APEUSDT','ARBUSDT','ARKMUSDT','ARUSDT',
    'AXSUSDT','BATUSDT','BELUSDT','BONKUSDT','CAKEUSDT','CELRUSDT','CFXUSDT','CHZUSDT',
    'COMPUSDT','COSUSDT','CRVUSDT','CVCUSDT','CVXUSDT','DASHUSDT','DEXEUSDT','DUSKUSDT',
    'DYDXUSDT','EDUUSDT','ENSUSDT','EURUSDT','FETUSDT','FIDAUSDT','FLOKIUSDT','GALAUSDT',
    'GMTUSDT','GRTUSDT','HFTUSDT','HIGHUSDT','IDUSDT','IMXUSDT','INJUSDT','IOTAUSDT',
    'JSTUSDT','JTOUSDT','JUPUSDT','LAZIOUSDT','LDOUSDT','LUNCUSDT','MBOXUSDT','MEMEUSDT',
    'MOVRUSDT','NFPUSDT','OPUSDT','ORDIUSDT','PAXGUSDT','PENDLEUSDT','PEPEUSDT','PHAUSDT',
    'PONDUSDT','PSGUSDT','PYRUSDT','PYTHUSDT','QNTUSDT','QUICKUSDT','RAYUSDT','RIFUSDT',
    'RONINUSDT','ROSEUSDT','RSRUSDT','SANDUSDT','SEIUSDT','SNXUSDT','STGUSDT','STORJUSDT',
    'STXUSDT','SUIUSDT','TIAUSDT','TLMUSDT','USTCUSDT','VETUSDT','VICUSDT','VTHOUSDT',
    'WLDUSDT','XTZUSDT','ZECUSDT','ZENUSDT',
]
TOP_50_SYMBOLS = ALL_SYMBOLS[:50]  # первые 50 для быстрого теста

# IS / OOS сплит
IS_START  = "2023-01-01"
IS_END    = "2024-06-30"
OOS_START = "2024-07-01"
OOS_END   = "2025-12-31"


def load_ohlcv(symbol: str, timeframe: str = "1h",
               start: str = None, end: str = None) -> pd.DataFrame:
    """
    Загружает OHLCV для одного символа из DuckDB,
    ресэмплирует 1m → нужный таймфрейм.
    """
    if timeframe not in TIMEFRAME_MAP:
        raise ValueError(f"Таймфрейм {timeframe} не поддерживается. Выбери: {list(TIMEFRAME_MAP)}")

    interval = TIMEFRAME_MAP[timeframe]

    where_parts = [f"symbol = '{symbol}'"]
    if start:
        where_parts.append(f"CAST(open_time AS TIMESTAMP) >= TIMESTAMP '{start}'")
    if end:
        where_parts.append(f"CAST(open_time AS TIMESTAMP) <  TIMESTAMP '{end} 23:59:59'")
    where = " AND ".join(where_parts)

    with duckdb.connect(str(DB_PATH), read_only=True) as conn:
        df = _load_and_resample(conn, symbol, timeframe, start, end, where)

    df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
    df = df.set_index("datetime").sort_index()
    df = df.dropna(subset=["close"])
    return df


def _load_and_resample(conn, symbol: str, timeframe: str,
                       start: str, end: str, where: str = None) -> pd.DataFrame:
    """Загружаем 1m и ресэмплируем в pandas."""
    if where is None:
        where_parts = [f"symbol = '{symbol}'"]
        if start:
            where_parts.append(f"CAST(open_time AS TIMESTAMP) >= TIMESTAMP '{start}'")
        if end:
            where_parts.append(f"CAST(open_time AS TIMESTAMP) < TIMESTAMP '{end} 23:59:59'")
        where = " AND ".join(where_parts)

    sql = f"SELECT open_time, open, high, low, close, volume FROM candles_1m WHERE {where} ORDER BY open_time"
    df = conn.execute(sql).fetchdf()
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
    df = df.set_index("open_time")

    rule = {"1h": "1h", "4h": "4h", "1d": "1D"}[timeframe]
    df = df.resample(rule).agg({
        "open":   "first",
        "high":   "max",
        "low":    "min",
        "close":  "last",
        "volume": "sum",
    }).dropna()
    df.index.name = "datetime"
    df = df.reset_index()
    return df


def load_all_symbols(timeframe: str = "1h", symbols: list = None,
                     split: str = "full") -> dict[str, pd.DataFrame]:
    """
    Загружает данные для всех символов.
    split: 'full' | 'is' | 'oos'
    """
    symbols = symbols or TOP_50_SYMBOLS
    start, end = {
        "full": (IS_START, OOS_END),
        "is":   (IS_START, IS_END),
        "oos":  (OOS_START, OOS_END),
    }[split]

    result = {}
    for sym in symbols:
        try:
            df = load_ohlcv(sym, timeframe, start, end)
            if len(df) > 100:
                result[sym] = df
        except Exception as e:
            print(f"  {sym}: ошибка {e}")
    return result


FUNDING_DIR = Path(__file__).parent / "funding"
BTC_DIR     = Path(__file__).parent / "btc"
FNG_PATH    = Path(__file__).parent / "feargreed.parquet"


def load_funding_rate(symbol: str) -> pd.DataFrame:
    """
    Реальная история funding rate с Binance Futures (data/fetch_funding.py).
    Возвращает DataFrame [funding_time, funding_rate] или пустой, если для
    символа funding никогда не публиковался (делистнутые/спот-only тикеры).
    """
    path = FUNDING_DIR / f"{symbol}_funding.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["funding_time", "funding_rate"])
    return pd.read_parquet(path)


def attach_funding(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Добавляет колонку funding_rate к бар-датафрейму (индекс datetime).
    merge_asof(direction='backward') — на баре t видно последнее значение
    funding, объявленное СТРОГО до t включительно. Без lookahead.
    Если реальных данных нет — колонка = NaN на всех барах
    (стратегия обязана НЕ торговать, а не подставлять прокси).
    """
    funding = load_funding_rate(symbol)
    out = df.copy()
    if len(funding) == 0:
        out["funding_rate"] = float("nan")
        return out
    left = out.reset_index().rename(columns={out.index.name or "index": "datetime"})
    left["datetime"] = left["datetime"].astype("datetime64[ns]")
    funding = funding.copy()
    funding["funding_time"] = funding["funding_time"].astype("datetime64[ns]")
    merged = pd.merge_asof(
        left.sort_values("datetime"), funding.sort_values("funding_time"),
        left_on="datetime", right_on="funding_time", direction="backward",
    )
    merged = merged.set_index("datetime")
    out["funding_rate"] = merged["funding_rate"].reindex(out.index)
    return out


def load_dominance(timeframe: str = "1h", start: str = None, end: str = None) -> pd.DataFrame:
    """
    Реальный индекс доминации BTC — фьючерс BTCDOMUSDT (data/fetch_btc.py).
    НЕ прокси на цену альт-пары. Возвращает OHLCV с datetime-индексом.
    """
    path = BTC_DIR / f"BTCDOMUSDT_{timeframe}.parquet"
    if not path.exists():
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.read_parquet(path).set_index("datetime").sort_index()
    if start:
        df = df[df.index >= pd.Timestamp(start)]
    if end:
        df = df[df.index <= pd.Timestamp(end) + pd.Timedelta(hours=23, minutes=59)]
    return df


def attach_dominance(df: pd.DataFrame, timeframe: str = "1h") -> pd.DataFrame:
    """Добавляет колонку btc_dom_close (реальный BTCDOMUSDT close) к бар-датафрейму, без lookahead."""
    dom = load_dominance(timeframe)
    out = df.copy()
    if len(dom) == 0:
        out["btc_dom_close"] = float("nan")
        return out
    left = out.reset_index().rename(columns={out.index.name or "index": "datetime"})
    left["datetime"] = left["datetime"].astype("datetime64[ns]")
    dom_r = dom.reset_index()[["datetime", "close"]].rename(columns={"close": "btc_dom_close"})
    dom_r["datetime"] = dom_r["datetime"].astype("datetime64[ns]")
    merged = pd.merge_asof(
        left.sort_values("datetime"), dom_r.sort_values("datetime"),
        on="datetime", direction="backward",
    )
    merged = merged.set_index("datetime")
    out["btc_dom_close"] = merged["btc_dom_close"].reindex(out.index)
    return out


def load_fear_greed() -> pd.DataFrame:
    """Реальный Crypto Fear & Greed Index (alternative.me, data/fetch_feargreed.py)."""
    if not FNG_PATH.exists():
        return pd.DataFrame(columns=["date", "fng_value"])
    return pd.read_parquet(FNG_PATH)


def attach_fear_greed(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет колонку fng_value к бар-датафрейму. Индекс публикуется раз в день
    (~00:00 UTC) — merge_asof backward гарантирует, что на баре видно только
    значение за уже закрывшийся день, не за текущий/будущий.
    """
    fng = load_fear_greed()
    out = df.copy()
    if len(fng) == 0:
        out["fng_value"] = float("nan")
        return out
    left = out.reset_index().rename(columns={out.index.name or "index": "datetime"})
    left["datetime"] = left["datetime"].astype("datetime64[ns]")
    fng = fng.copy()
    fng["date"] = fng["date"].astype("datetime64[ns]")
    merged = pd.merge_asof(
        left.sort_values("datetime"), fng.sort_values("date"),
        left_on="datetime", right_on="date", direction="backward",
    )
    merged = merged.set_index("datetime")
    out["fng_value"] = merged["fng_value"].reindex(out.index)
    return out


def get_available_symbols() -> list[str]:
    """Возвращает все символы в БД с достаточной историей."""
    with duckdb.connect(str(DB_PATH), read_only=True) as conn:
        rows = conn.execute("""
            SELECT symbol, COUNT(*) as n, MIN(open_time) as from_, MAX(open_time) as to_
            FROM candles_1m
            GROUP BY symbol
            HAVING n > 100000
            ORDER BY n DESC
        """).fetchdf()
    return rows["symbol"].tolist()


if __name__ == "__main__":
    print("Тест загрузки BTCUSDT 1h...")
    df = load_ohlcv("BTCUSDT", "1h", IS_START, OOS_END)
    print(f"  Строк: {len(df):,}")
    print(f"  Период: {df.index[0]} — {df.index[-1]}")
    print(df.tail(3))
