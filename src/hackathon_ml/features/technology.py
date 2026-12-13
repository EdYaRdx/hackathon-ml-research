"""Нормализация тегов технологий и кодирование признаков для логистической регрессии."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

# Слова о наградах могут напрямую кодировать исход; исключаем их из тегов и счётчика.
OUTCOME_LIKE = re.compile(
    r"(?<![a-z0-9])(?:winner|winning|won|award(?:ed|s)?|prize(?:s)?|finalist|"
    r"champion(?:s|ship)?|victory|first[\s_-]+place|second[\s_-]+place|third[\s_-]+place)(?![a-z0-9])",
    flags=re.IGNORECASE,
)


def normalize_and_screen_tags(value) -> tuple[tuple[str, ...], tuple[str, ...], int, int]:
    """Возвращает очищенные теги, подозрительные теги и два счётчика ошибок.

    Счётчики относятся к нестроковым значениям и тегам из одной пунктуации.
    """
    if not isinstance(value, list):
        return (), (), 0, 0
    # Один тег учитывается один раз на проект; сортировка ниже фиксирует порядок результата.
    normalized = set()
    non_string = 0
    punctuation_only = 0
    for item in value:
        if not isinstance(item, str):
            non_string += 1
            continue
        tag = item.strip().casefold()
        if not tag:
            continue
        if not any(character.isalnum() for character in tag):
            punctuation_only += 1
            continue
        normalized.add(tag)
    suspicious = tuple(sorted(tag for tag in normalized if OUTCOME_LIKE.search(tag)))
    technologies = tuple(sorted(tag for tag in normalized if tag not in suspicious))
    return technologies, suspicious, non_string, punctuation_only


def encode_technology_fold(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, MultiLabelBinarizer, list[int]]:
    """Строит матрицы признаков, словарь и счётчики неизвестных тегов тестовой выборки."""
    # Словарь строится только по обучающей выборке. Плотная матрица требует O(NV) памяти:
    # N — число проектов, V — число технологий обучающей выборки.
    encoder = MultiLabelBinarizer()
    x_train_tags = encoder.fit_transform(train["technology_tags"])
    training_vocabulary = set(encoder.classes_)
    # Для неизвестных тестовых тегов нет столбцов, но technology_count их учитывает.
    test_tags_seen_in_train = [
        tuple(tag for tag in tags if tag in training_vocabulary)
        for tags in test["technology_tags"]
    ]
    x_test_tags = encoder.transform(test_tags_seen_in_train)
    unseen_counts = [sum(tag not in training_vocabulary for tag in tags) for tags in test["technology_tags"]]

    # Среднее и стандартное отклонение счётчика оцениваются по train. Индикаторы остаются 0/1.
    count_scaler = StandardScaler()
    x_train_count = count_scaler.fit_transform(train[["technology_count"]])
    x_test_count = count_scaler.transform(test[["technology_count"]])
    x_train = np.column_stack((x_train_tags, x_train_count))
    x_test = np.column_stack((x_test_tags, x_test_count))
    return x_train, x_test, encoder, unseen_counts
