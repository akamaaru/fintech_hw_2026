"""Визуализация смоделированных винтажных кривых Cost of Risk (CoR).

Модуль носит вспомогательный характер и помогает быстро визуально проверить
результаты симуляции (кривые по поколениям и теоретическую кривую h(t)).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def plot_series_vintages(
    df: pd.DataFrame,
    series_id: int,
    max_vintages: int = 8,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """Строит график кривых CoR(t) по поколениям для выбранной серии эксперимента.

    Параметры
    ----------
    df : pd.DataFrame
        Выходная таблица из simulate_experiments / simulate_series.
    series_id : int
        Номер серии эксперимента, которую нужно отобразить.
    max_vintages : int, default=8
        Максимальное количество поколений на графике (чтобы график оставался читаемым).
    save_path : str | Path, optional
        Если указан путь, график сохраняется в файл (например, PNG).
    show : bool, default=False
        Если True, открывает окно matplotlib.
    """
    import matplotlib.pyplot as plt
    series_df = df[df["series"] == series_id]
    if series_df.empty:
        raise ValueError(f"В таблице нет данных для серии series={series_id}.")

    unique_vintages = sorted(series_df["generation_date"].unique())[:max_vintages]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    for gen_date in unique_vintages:
        vintage_df = series_df[series_df["generation_date"] == gen_date].sort_values("t")
        label = pd.Timestamp(gen_date).strftime("%d.%m.%Y")
        ax.plot(vintage_df["t"], vintage_df["CoR"], marker="o", markersize=2.5, alpha=0.8, label=label)

    # Поверх винтажей показываем истинную базовую кривую h(t) = CoR(t) - r(t)
    first_vintage = series_df[series_df["generation_date"] == unique_vintages[0]].sort_values("t")
    base_curve = first_vintage["CoR"] - first_vintage["r"]
    ax.plot(
        first_vintage["t"],
        base_curve,
        color="black",
        linestyle="--",
        linewidth=2.0,
        label="Базовая функция h(t)",
    )

    ax.set_title(f"Динамика Cost of Risk по поколениям (серия {series_id})")
    ax.set_xlabel("Месяц жизни кредита, t")
    ax.set_ylabel("Cost of Risk (CoR)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(title="Поколение", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()

    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
