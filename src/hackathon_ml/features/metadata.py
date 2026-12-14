"""Числовые признаки из метаданных проектов и их стандартизация по обучающей выборке."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CONTINUOUS_METADATA = (
    "description_chars",
    "description_words",
    "tagline_chars",
    "tagline_words",
    "unique_github_repositories",
    "unique_readme_repositories",
)
BINARY_METADATA = ("github_url_present", "readme_content_present", "video_link_present")
METADATA_FEATURES = CONTINUOUS_METADATA + BINARY_METADATA


def metadata_values(frame: pd.DataFrame) -> np.ndarray:
    """Возвращает девять числовых признаков в порядке METADATA_FEATURES."""
    values = frame.loc[:, list(METADATA_FEATURES)].to_numpy(dtype=float, copy=True)
    # Ноль обозначает измеренную длину или отсутствие материала. Пропуски отклоняются.
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Метаданные должны быть конечными неотрицательными числами без пропусков")
    if not np.isin(values[:, len(CONTINUOUS_METADATA) :], [0, 1]).all():
        raise ValueError("Признаки наличия материалов должны содержать только 0/1")
    # log1p сжимает правый хвост длин и счётчиков; нулевые значения допустимы.
    values[:, : len(CONTINUOUS_METADATA)] = np.log1p(values[:, : len(CONTINUOUS_METADATA)])
    return values


def encode_metadata_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Настраивает стандартизацию по train и применяет её к обеим выборкам."""
    scaler = StandardScaler()
    x_train = scaler.fit_transform(metadata_values(train))
    x_test = scaler.transform(metadata_values(test))
    return x_train, x_test, scaler
