"""
Quality Score /100 — составной скор стратегии.
Вдохновлён видео: https://www.youtube.com/watch?v=XFocx6K4Ers
"""


def quality_score(sharpe: float, cagr: float, max_dd: float,
                  equity_r2: float, n_trades: int) -> int:
    """
    Максимум 100 баллов:
      Sharpe     — до 30 (лучший предиктор качества)
      CAGR       — до 20
      Max DD     — до 20 (меньше просадка = лучше)
      Equity R²  — до 20 (прямолинейность роста)
      N trades   — до 10 (нужна статистическая значимость)
    """
    # Sharpe: 0→0, 1→15, 2→30
    s_score = min(sharpe / 2.0, 1.0) * 30
    s_score = max(0.0, s_score)

    # CAGR: 0→0, 50%→10, 100%→20
    c_score = min(cagr / 100.0, 1.0) * 20
    c_score = max(0.0, c_score)

    # MaxDD: 0% → 20 баллов, -50% → 0 баллов
    dd_score = max(0.0, 1.0 + max_dd / 50.0) * 20

    # Equity R²: 0→0, 1→20
    r2_score = max(0.0, equity_r2) * 20

    # N trades: 0→0, 100→5, 200+→10
    t_score = min(n_trades / 200.0, 1.0) * 10

    total = s_score + c_score + dd_score + r2_score + t_score
    return int(round(total))


def quality_label(score: int) -> str:
    if score >= 60: return "EXCELLENT"
    if score >= 45: return "GOOD"
    if score >= 30: return "FAIR"
    if score >= 15: return "POOR"
    return "TRASH"
