"""Пакет симуляции винтажей просрочки (Cost of Risk).

Публичный API для удобного импорта другими группами:
    from cor_simulator import (
        SeriesConfig,
        load_experiment_matrix,
        simulate_series,
        simulate_experiments,
        save_simulation_results,
        plot_series_vintages,
    )
"""

from cor_simulator.config import (
    MATRIX_COLUMNS,
    REQUIRED_MATRIX_COLUMNS,
    SeriesConfig,
    load_experiment_matrix,
    parse_date,
    parse_experiment_matrix,
)
from cor_simulator.models import (
    FunctionType,
    compute_base_cor,
    normalize_func_type,
    sample_error,
)
from cor_simulator.simulator import (
    DEFAULT_MIN_T,
    OUTPUT_COLUMNS,
    generate_vintage_dates,
    months_between,
    save_simulation_results,
    simulate_experiments,
    simulate_series,
)
from cor_simulator.visualization import plot_series_vintages

__all__ = [
    "DEFAULT_MIN_T",
    "FunctionType",
    "MATRIX_COLUMNS",
    "OUTPUT_COLUMNS",
    "REQUIRED_MATRIX_COLUMNS",
    "SeriesConfig",
    "compute_base_cor",
    "generate_vintage_dates",
    "load_experiment_matrix",
    "months_between",
    "normalize_func_type",
    "parse_date",
    "parse_experiment_matrix",
    "plot_series_vintages",
    "sample_error",
    "save_simulation_results",
    "simulate_experiments",
    "simulate_series",
]
