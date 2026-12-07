"""Математические модели динамики Cost of Risk (CoR) и генерация погрешности.

Реализует формулу (1) из постановки задачи:
    CoR(t) = h(a, b, t) + r(t),

где:
    - h(a, b, t) — детерминированная функция времени одного из двух типов:
        1) степенная ("power"):      h(a, b, t) = a2 * t^b + a1 * t + a0
        2) логарифмическая ("log"):  h(a, t)    = a1 * ln(t) + a0
    - r(t) ~ Uniform(-c * |h|, c * |h|) — случайная аддитивная погрешность,
      пропорциональная значению базовой функции h(a, b, t).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

FunctionType = Literal["power", "log"]

# Псевдонимы названий функций для удобства пользователей при вводе матрицы параметров
FUNCTION_TYPE_ALIASES: dict[str, FunctionType] = {
    "power": "power",
    "pow": "power",
    "power_linear": "power",
    "1": "power",
    "log": "log",
    "ln": "log",
    "logarithmic": "log",
    "2": "log",
}


def normalize_func_type(raw_func_type: str | int) -> FunctionType:
    """Приводит обозначение типа функции к каноническому виду ('power' или 'log').

    Поддерживаются варианты:
        - для степенной: 'power', 'pow', 'power_linear', '1', 1
        - для логарифмической: 'log', 'ln', 'logarithmic', '2', 2
    """
    key = str(raw_func_type).strip().lower()
    if key not in FUNCTION_TYPE_ALIASES:
        supported = ", ".join(sorted({"power", "log"}))
        raise ValueError(
            f"Неизвестный тип функции: {raw_func_type!r}. "
            f"Поддерживаемые значения: {supported} (или 1 / 2)."
        )
    return FUNCTION_TYPE_ALIASES[key]


def compute_base_cor(
    t: NDArray[np.float64] | NDArray[np.int64],
    func_type: FunctionType,
    a0: float,
    a1: float,
    a2: float | None = None,
    b: float | None = None,
) -> NDArray[np.float64]:
    """Вычисляет базовую (без шума) функцию динамики просрочки h(a, b, t).

    Параметры
    ----------
    t : np.ndarray
        Вектор положительных номеров месяцев с момента выдачи кредита (t > 0).
    func_type : {'power', 'log'}
        Тип функции динамики просрочки.
    a0, a1 : float
        Коэффициенты a0 и a1.
    a2, b : float, optional
        Коэффициент a2 и показатель степени b (обязательны для func_type='power').

    Возвращает
    ----------
    np.ndarray
        Массив значений h(a, b, t) типа float64.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    if np.any(t_arr <= 0):
        raise ValueError("Значения месяца t должны быть строго положительными (t > 0).")

    if func_type == "power":
        if a2 is None or b is None or np.isnan(a2) or np.isnan(b):
            raise ValueError(
                "Для функции типа 'power' необходимо задать параметры a2 и b."
            )
        return a2 * np.power(t_arr, b) + a1 * t_arr + a0

    if func_type == "log":
        return a1 * np.log(t_arr) + a0

    raise ValueError(f"Неподдерживаемый тип функции: {func_type!r}")


def sample_error(
    h_values: NDArray[np.float64],
    c: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Генерирует случайную погрешность r(t) ~ Uniform[-c * h, c * h].

    Если c == 0, возвращается массив нулей.
    Использование abs(h_values) гарантирует корректный отрезок [-c*|h|, c*|h|],
    даже если при некоторых параметрах h(a, b, t) окажется отрицательным
    (при h >= 0 это в точности [-c * h, c * h]).
    """
    if c < 0:
        raise ValueError(f"Параметр погрешности c должен быть неотрицательным, получено: {c}")

    h_arr = np.asarray(h_values, dtype=np.float64)
    if c == 0:
        return np.zeros_like(h_arr, dtype=np.float64)

    half_width = c * np.abs(h_arr)
    return rng.uniform(low=-half_width, high=half_width)
