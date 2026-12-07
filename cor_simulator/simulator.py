"""Ядро симуляции винтажей Cost of Risk (CoR).

Формирует таблицу данных о динамике Cost of Risk по поколениям кредитного
портфеля для одной серии или сразу для матрицы серий эксперимента.

Выходная таблица по умолчанию имеет точный формат из постановки задачи:
    series | generation_date | t | a0 | a1 | a2 | b | c | r | CoR
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from cor_simulator.config import ExperimentMatrixInput, SeriesConfig, parse_experiment_matrix
from cor_simulator.models import compute_base_cor, sample_error

# Минимальный месяц жизни кредита, с которого моделируется CoR (согласно заданию)
DEFAULT_MIN_T: int = 4

# Строгий порядок столбцов выходной таблицы из постановки задачи
OUTPUT_COLUMNS: list[str] = [
    "series",
    "generation_date",
    "t",
    "a0",
    "a1",
    "a2",
    "b",
    "c",
    "r",
    "CoR",
]


def generate_vintage_dates(start_date: pd.Timestamp, n_gen: int) -> list[pd.Timestamp]:
    """Генерирует даты n_gen последовательных ежемесячных поколений кредитов.

    Если первая дата приходится на конец месяца (например, 31.01.2021 или 28.02.2021),
    все последующие поколения также формируются на конец соответствующего месяца
    (28.02.2021, 31.03.2021, 30.04.2021, ...).
    Иначе день месяца сохраняется с помощью DateOffset(months=k).
    """
    start = pd.Timestamp(start_date).normalize()
    if start.is_month_end:
        dates = pd.date_range(start=start, periods=n_gen, freq="ME")
        return [ts.normalize() for ts in dates]

    return [(start + pd.DateOffset(months=k)).normalize() for k in range(n_gen)]


def months_between(generation_date: pd.Timestamp, rep_date: pd.Timestamp) -> int:
    """Вычисляет число полных месяцев от generation_date до rep_date.

    Примеры:
        - 31.01.2021 -> 31.03.2025 : 50 месяцев
        - 28.02.2021 -> 31.03.2025 : 49 месяцев
        - 31.01.2021 -> 28.02.2021 : 1 месяц
    """
    gen = pd.Timestamp(generation_date).normalize()
    rep = pd.Timestamp(rep_date).normalize()

    diff = (rep.year - gen.year) * 12 + (rep.month - gen.month)

    # Если отчетная дата не является концом месяца и её день меньше дня выдачи,
    # последний месяц ещё не полностью завершился.
    if not rep.is_month_end and rep.day < gen.day:
        diff -= 1

    return diff


def simulate_series(
    config: SeriesConfig,
    rng: np.random.Generator | None = None,
    min_t: int = DEFAULT_MIN_T,
    include_func_type: bool = False,
    include_base_h: bool = False,
) -> pd.DataFrame:
    """Симулирует винтажи Cost of Risk для одной серии эксперимента.

    Параметры
    ----------
    config : SeriesConfig
        Параметры серии эксперимента (п. 1–6).
    rng : np.random.Generator, optional
        Генератор случайных чисел (для воспроизводимости результатов).
        Если не передан, создаётся новый генератор без фиксированного seed.
    min_t : int, default=4
        Минимальный месяц жизни поколения t (по условию задачи — 4).
    include_func_type : bool, default=False
        Если True, добавляет служебный столбец 'func_type' ('power' / 'log').
    include_base_h : bool, default=False
        Если True, добавляет служебный столбец 'h' (теоретическое значение без погрешности).

    Возвращает
    ----------
    pd.DataFrame
        Таблица с результатами симуляции для данной серии.
    """
    if min_t < 1:
        raise ValueError(f"Минимальный месяц min_t должен быть >= 1, получено: {min_t}.")

    generator = rng if rng is not None else np.random.default_rng()
    vintage_dates = generate_vintage_dates(config.generation_date, config.n_gen)

    frames: list[pd.DataFrame] = []
    skipped_vintages = 0

    a2_val = np.nan if config.a2 is None else config.a2
    b_val = np.nan if config.b is None else config.b

    for gen_date in vintage_dates:
        max_t = months_between(gen_date, config.rep_date)
        if max_t < min_t:
            skipped_vintages += 1
            continue

        t_values = np.arange(min_t, max_t + 1, dtype=np.int64)
        h_values = compute_base_cor(
            t=t_values,
            func_type=config.func_type,
            a0=config.a0,
            a1=config.a1,
            a2=config.a2,
            b=config.b,
        )
        r_values = sample_error(h_values=h_values, c=config.c, rng=generator)
        cor_values = h_values + r_values

        n_rows = len(t_values)
        row_data: dict[str, object] = {
            "series": np.full(n_rows, config.series, dtype=np.int64),
            "generation_date": pd.Series([gen_date] * n_rows, dtype="datetime64[ns]"),
            "t": t_values,
            "a0": np.full(n_rows, config.a0, dtype=np.float64),
            "a1": np.full(n_rows, config.a1, dtype=np.float64),
            "a2": np.full(n_rows, a2_val, dtype=np.float64),
            "b": np.full(n_rows, b_val, dtype=np.float64),
            "c": np.full(n_rows, config.c, dtype=np.float64),
            "r": r_values,
            "CoR": cor_values,
        }
        if include_func_type:
            row_data["func_type"] = [config.func_type] * n_rows
        if include_base_h:
            row_data["h"] = h_values

        frames.append(pd.DataFrame(row_data))

    if skipped_vintages > 0:
        warnings.warn(
            f"Серия {config.series}: пропущено поколений — {skipped_vintages} из {config.n_gen}, "
            f"так как на отчетную дату {config.rep_date.strftime('%d.%m.%Y')} "
            f"их возраст меньше {min_t} мес.",
            UserWarning,
            stacklevel=2,
        )

    columns = _build_output_columns(include_func_type, include_base_h)
    if not frames:
        return _empty_result_frame(columns)

    return pd.concat(frames, ignore_index=True)[columns]


def simulate_experiments(
    experiments: ExperimentMatrixInput,
    seed: int | None = None,
    min_t: int = DEFAULT_MIN_T,
    include_func_type: bool = False,
    include_base_h: bool = False,
) -> pd.DataFrame:
    """Запускает симуляцию для всей матрицы серий эксперимента.

    Параметры
    ----------
    experiments : pd.DataFrame | Sequence[SeriesConfig] | Sequence[dict]
        Матрица параметров эксперимента: строки соответствуют сериям,
        столбцы — параметрам из п. 1–6 постановки задачи.
    seed : int, optional
        Зерно генератора случайных чисел для полной воспроизводимости результатов.
    min_t : int, default=4
        Минимальный месяц t (по условию задачи — 4).
    include_func_type : bool, default=False
        Добавлять ли столбец 'func_type' в итоговую таблицу.
    include_base_h : bool, default=False
        Добавлять ли столбец 'h' (базовое значение без шума) в итоговую таблицу.

    Возвращает
    ----------
    pd.DataFrame
        Объединённая таблица результатов симуляции по всем сериям.
    """
    configs = parse_experiment_matrix(experiments)
    rng = np.random.default_rng(seed)

    series_frames = [
        simulate_series(
            config=cfg,
            rng=rng,
            min_t=min_t,
            include_func_type=include_func_type,
            include_base_h=include_base_h,
        )
        for cfg in configs
    ]

    columns = _build_output_columns(include_func_type, include_base_h)
    non_empty = [df for df in series_frames if not df.empty]
    if not non_empty:
        return _empty_result_frame(columns)

    return pd.concat(non_empty, ignore_index=True)[columns]


def save_simulation_results(
    df: pd.DataFrame,
    output_path: str | Path,
    date_format: str = "%d.%m.%Y",
    sep: str = ",",
) -> Path:
    """Сохраняет итоговую таблицу симуляции в CSV-файл.

    По умолчанию даты сохраняются в формате DD.MM.YYYY (как в примере задания: 31.01.2021).
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, sep=sep, date_format=date_format)
    return path


def _build_output_columns(include_func_type: bool, include_base_h: bool) -> list[str]:
    columns = list(OUTPUT_COLUMNS)
    if include_func_type:
        columns.append("func_type")
    if include_base_h:
        columns.append("h")
    return columns


def _empty_result_frame(columns: list[str]) -> pd.DataFrame:
    dtypes: dict[str, str] = {
        "series": "int64",
        "generation_date": "datetime64[ns]",
        "t": "int64",
        "a0": "float64",
        "a1": "float64",
        "a2": "float64",
        "b": "float64",
        "c": "float64",
        "r": "float64",
        "CoR": "float64",
        "func_type": "object",
        "h": "float64",
    }
    return pd.DataFrame({col: pd.Series(dtype=dtypes[col]) for col in columns})
