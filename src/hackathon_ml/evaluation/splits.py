"""Hold out a whole event, preserving project order within each partition."""
from __future__ import annotations

import pandas as pd


def split_event(data: pd.DataFrame, heldout_event: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the seven-event train and one-event test (or synthetic equivalents)."""
    train = data.loc[data["hackathon"] != heldout_event].reset_index(drop=True)
    test = data.loc[data["hackathon"] == heldout_event].reset_index(drop=True)
    if len(test) == 0 or set(test["is_winner"].unique()) != {0, 1}:
        raise RuntimeError(f"Held-out event {heldout_event!r} must contain both classes")
    if set(train["is_winner"].unique()) != {0, 1}:
        raise RuntimeError(f"Training data without {heldout_event!r} must contain both classes")
    return train, test
