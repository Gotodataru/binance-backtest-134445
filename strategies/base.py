"""
Базовый класс стратегии.
Каждая стратегия возвращает (entries, exits) — pd.Series bool.
"""
import pandas as pd
from dataclasses import dataclass


@dataclass
class SignalResult:
    entries: pd.Series   # True = входим в лонг
    exits:   pd.Series   # True = выходим из лонга


class Strategy:
    name: str = "base"

    def signals(self, df: pd.DataFrame, **params) -> SignalResult:
        raise NotImplementedError

    def param_grid(self) -> list[dict]:
        raise NotImplementedError
