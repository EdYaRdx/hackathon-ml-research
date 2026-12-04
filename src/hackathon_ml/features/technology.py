"""Technology normalization and train-only baseline encoding."""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

# These terms are not technologies in this task; treat them as possible direct
# outcome labels and exclude matching tags from both the indicator features and count.
OUTCOME_LIKE = re.compile(
    r"(?<![a-z0-9])(?:winner|winning|won|award(?:ed|s)?|prize(?:s)?|finalist|"
    r"champion(?:s|ship)?|victory|first[\s_-]+place|second[\s_-]+place|third[\s_-]+place)(?![a-z0-9])",
    flags=re.IGNORECASE,
)


def normalize_and_screen_tags(value) -> tuple[tuple[str, ...], tuple[str, ...], int, int]:
    """Normalize tags, discard punctuation-only noise, and screen outcome labels."""
    if not isinstance(value, list):
        return (), (), 0, 0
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
    """Return train/test X, fitted vocabulary and unknown test-tag counts.

    Inputs contain normalized technology_tags and technology_count. The numeric
    count includes unknown test tags, preserving the original baseline design.
    """
    # Fit the indicator vocabulary on train only. A technology unseen in train
    # is omitted from test indicators, never added by looking at the test event.
    encoder = MultiLabelBinarizer()
    x_train_tags = encoder.fit_transform(train["technology_tags"])
    training_vocabulary = set(encoder.classes_)
    test_tags_seen_in_train = [
        tuple(tag for tag in tags if tag in training_vocabulary)
        for tags in test["technology_tags"]
    ]
    x_test_tags = encoder.transform(test_tags_seen_in_train)
    unseen_counts = [sum(tag not in training_vocabulary for tag in tags) for tags in test["technology_tags"]]

    # Standardize only the numeric count, fitting mean and standard deviation
    # on train. The technology indicators remain binary 0/1 columns.
    count_scaler = StandardScaler()
    x_train_count = count_scaler.fit_transform(train[["technology_count"]])
    x_test_count = count_scaler.transform(test[["technology_count"]])
    x_train = np.column_stack((x_train_tags, x_train_count))
    x_test = np.column_stack((x_test_tags, x_test_count))
    return x_train, x_test, encoder, unseen_counts
