"""Конфигурация серий эксперимента, валидация параметров и чтение матрицы экспериментов.

Каждая серия эксперимента задаётся набором параметров (п. 1–6 из постановки задачи):
    1) n_gen            — количество поколений кредитов (N_gen)
    2) generation_date  — дата первого анализируемого поколения (например, '31.01.2021')
    3) rep_date         — отчетная дата (например, '31.03.2025')
    4) func_type        — тип функции динамики просрочки ('power' или 'log')
    5) a0, a1, a2, b    — параметры функции (для 'log' параметры a2 и b можно не задавать)
    6) c                — предельная относительная величина модельной погрешности (c >= 0)

Набор серий удобно передавать в виде матрицы (pandas.DataFrame, списка словарей,
списка SeriesConfig или CSV-файла), где строки — серии эксперимента, а столбцы — параметры.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from cor_simulator.models import FunctionType, normalize_func_type

DateInput = str | date | datetime | pd.Timestamp

# Обязательные столбцы во входной матрице экспериментов
REQUIRED_MATRIX_COLUMNS: tuple[str, ...] = (
    "n_gen",
    "generation_date",
    "rep_date",
    "func_type",
    "a0",
    "a1",
    "c",
)

# Все поддерживаемые столбцы матрицы экспериментов в каноническом порядке
MATRIX_COLUMNS: tuple[str, ...] = (
    "series",
    "n_gen",
    "generation_date",
    "rep_date",
    "func_type",
    "a0",
    "a1",
    "a2",
    "b",
    "c",
)


def parse_date(value: DateInput, field_name: str = "date") -> pd.Timestamp:
    """Преобразует дату в pd.Timestamp.

    Поддерживает форматы:
        - 'DD.MM.YYYY' (например, '31.01.2021')
        - 'YYYY-MM-DD' (например, '2021-01-31')
        - datetime.date, datetime.datetime, pd.Timestamp
    """
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError(f"Поле '{field_name}' не может быть пустым (NaT).")
        return value.normalize()

    if isinstance(value, (date, datetime)):
        return pd.Timestamp(value).normalize()

    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"Поле '{field_name}' не может быть пустой строкой.")
        # Сначала пробуем явный формат из условия задачи (DD.MM.YYYY), затем ISO (YYYY-MM-DD)
        for fmt in ("%d.%m.%Y", "%Y-%m-%d", "%d/%m/%Y"):
            try:
                return pd.to_datetime(text, format=fmt).normalize()
            except ValueError:
                continue
        raise ValueError(
            f"Не удалось разобрать дату {value!r} в поле '{field_name}'. "
            "Используйте формат 'DD.MM.YYYY' (например, '31.01.2021') или 'YYYY-MM-DD'."
        )

    raise TypeError(
        f"Неподдерживаемый тип даты в поле '{field_name}': {type(value).__name__}."
    )


def _to_optional_float(value: Any, field_name: str) -> float | None:
    """Преобразует необязательный числовой параметр (a2, b) в float или None."""
    if value is None:
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    if pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Параметр '{field_name}' должен быть числом, получено: {value!r}"
        ) from exc


def _to_required_float(value: Any, field_name: str) -> float:
    """Преобразует обязательный числовой параметр в float."""
    parsed = _to_optional_float(value, field_name)
    if parsed is None:
        raise ValueError(f"Обязательный параметр '{field_name}' не задан.")
    return parsed


@dataclass(frozen=True)
class SeriesConfig:
    """Набор параметров для одной серии эксперимента.

    Атрибуты
    --------
    n_gen : int
        Количество поколений кредитов (N_gen >= 1).
    generation_date : pd.Timestamp
        Дата первого анализируемого поколения.
    rep_date : pd.Timestamp
        Отчетная дата, по состоянию на которую формируются данные.
    func_type : {'power', 'log'}
        Тип функции динамики просрочки.
    a0 : float
        Свободный член a0.
    a1 : float
        Коэффициент a1 (при t для 'power' или при ln(t) для 'log').
    a2 : float | None
        Коэффициент a2 при t^b (обязателен для 'power', для 'log' — None).
    b : float | None
        Показатель степени b (обязателен для 'power', для 'log' — None).
    c : float
        Предельная относительная величина модельной погрешности (c >= 0).
    series : int
        Порядковый номер (идентификатор) серии эксперимента.
    """

    n_gen: int
    generation_date: pd.Timestamp
    rep_date: pd.Timestamp
    func_type: FunctionType
    a0: float
    a1: float
    c: float
    a2: float | None = None
    b: float | None = None
    series: int = 1

    def __post_init__(self) -> None:
        # Нормализуем типы полей, чтобы SeriesConfig было удобно создавать напрямую из строк
        object.__setattr__(self, "func_type", normalize_func_type(self.func_type))
        object.__setattr__(
            self, "generation_date", parse_date(self.generation_date, "generation_date")
        )
        object.__setattr__(self, "rep_date", parse_date(self.rep_date, "rep_date"))
        object.__setattr__(self, "a0", _to_required_float(self.a0, "a0"))
        object.__setattr__(self, "a1", _to_required_float(self.a1, "a1"))
        object.__setattr__(self, "c", _to_required_float(self.c, "c"))

        parsed_a2 = _to_optional_float(self.a2, "a2")
        parsed_b = _to_optional_float(self.b, "b")

        if self.func_type == "log":
            # Для логарифмической функции параметры a2 и b не используются
            parsed_a2 = None
            parsed_b = None
        else:
            if parsed_a2 is None or parsed_b is None:
                raise ValueError(
                    f"Серия {self.series}: для функции 'power' необходимо задать параметры 'a2' и 'b'."
                )

        object.__setattr__(self, "a2", parsed_a2)
        object.__setattr__(self, "b", parsed_b)

        if not isinstance(self.n_gen, (int, np.integer)) or isinstance(self.n_gen, bool):
            raise ValueError(
                f"Серия {self.series}: 'n_gen' должно быть целым числом, получено: {self.n_gen!r}"
            )
        object.__setattr__(self, "n_gen", int(self.n_gen))

        if self.n_gen < 1:
            raise ValueError(
                f"Серия {self.series}: количество поколений 'n_gen' должно быть >= 1, "
                f"получено: {self.n_gen}."
            )

        if self.c < 0:
            raise ValueError(
                f"Серия {self.series}: параметр погрешности 'c' должен быть >= 0, "
                f"получено: {self.c}."
            )

        if self.generation_date > self.rep_date:
            raise ValueError(
                f"Серия {self.series}: дата первого поколения ({self.generation_date.strftime('%d.%m.%Y')}) "
                f"не может быть позже отчетной даты ({self.rep_date.strftime('%d.%m.%Y')})."
            )

        if not isinstance(self.series, (int, np.integer)) or isinstance(self.series, bool):
            raise ValueError(
                f"Идентификатор 'series' должен быть целым числом, получено: {self.series!r}"
            )
        object.__setattr__(self, "series", int(self.series))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any], default_series: int = 1) -> SeriesConfig:
        """Создаёт SeriesConfig из словаря или строки DataFrame."""
        missing = [col for col in REQUIRED_MATRIX_COLUMNS if col not in data]
        if missing:
            raise ValueError(
                f"В описании серии отсутствуют обязательные поля: {', '.join(missing)}."
            )

        raw_series = data.get("series", default_series)
        if raw_series is None or (isinstance(raw_series, float) and np.isnan(raw_series)):
            series_id = default_series
        else:
            series_id = int(raw_series)

        raw_n_gen = data["n_gen"]
        if pd.isna(raw_n_gen):
            raise ValueError(f"Серия {series_id}: параметр 'n_gen' не задан.")
        # Поддерживаем целые значения, прочитанные из CSV как float (например, 12.0)
        if isinstance(raw_n_gen, float) and not raw_n_gen.is_integer():
            raise ValueError(
                f"Серия {series_id}: 'n_gen' должно быть целым числом, получено: {raw_n_gen}."
            )
        n_gen = int(raw_n_gen)

        return cls(
            series=series_id,
            n_gen=n_gen,
            generation_date=data["generation_date"],
            rep_date=data["rep_date"],
            func_type=data["func_type"],
            a0=data["a0"],
            a1=data["a1"],
            a2=data.get("a2", None),
            b=data.get("b", None),
            c=data["c"],
        )


ExperimentMatrixInput = (
    pd.DataFrame
    | Sequence[SeriesConfig]
    | Sequence[Mapping[str, Any]]
)


def parse_experiment_matrix(experiments: ExperimentMatrixInput) -> list[SeriesConfig]:
    """Преобразует входную матрицу параметров в валидированный список SeriesConfig.

    Принимает:
        - pandas.DataFrame (строки — серии эксперимента, столбцы — параметры)
        - список объектов SeriesConfig
        - список словарей с параметрами серий
    """
    if isinstance(experiments, pd.DataFrame):
        if experiments.empty:
            raise ValueError("Матрица экспериментов пуста (0 строк).")
        missing = [col for col in REQUIRED_MATRIX_COLUMNS if col not in experiments.columns]
        if missing:
            raise ValueError(
                f"В матрице экспериментов отсутствуют обязательные столбцы: {', '.join(missing)}."
            )
        configs = [
            SeriesConfig.from_mapping(row.to_dict(), default_series=idx)
            for idx, (_, row) in enumerate(experiments.iterrows(), start=1)
        ]
    else:
        items = list(experiments)
        if not items:
            raise ValueError("Список серий эксперимента пуст.")
        configs = []
        for idx, item in enumerate(items, start=1):
            if isinstance(item, SeriesConfig):
                configs.append(item)
            elif isinstance(item, Mapping):
                configs.append(SeriesConfig.from_mapping(item, default_series=idx))
            else:
                raise TypeError(
                    f"Элемент #{idx} должен быть SeriesConfig или dict, "
                    f"получено: {type(item).__name__}."
                )

    # Проверяем уникальность номеров серий, чтобы избежать путаницы в итоговой таблице
    series_ids = [cfg.series for cfg in configs]
    if len(series_ids) != len(set(series_ids)):
        raise ValueError(
            f"Номера серий в матрице экспериментов должны быть уникальными, получено: {series_ids}."
        )

    return configs


def load_experiment_matrix(csv_path: str | Path, sep: str = ",") -> list[SeriesConfig]:
    """Загружает матрицу параметров экспериментов из CSV-файла."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл матрицы экспериментов не найден: {path}")

    df = pd.read_csv(path, sep=sep)
    return parse_experiment_matrix(df)
