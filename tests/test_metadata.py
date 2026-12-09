"""Проверки фиксированного набора метаданных и обучения scaler только на train."""
import numpy as np
import pandas as pd
import pytest

from hackathon_ml.features.metadata import METADATA_FEATURES, encode_metadata_fold, metadata_values


def small_metadata():
    frame = pd.DataFrame({name: [0., 1.] for name in METADATA_FEATURES})
    frame["outcome"] = ["non_winner", "winner"]
    return frame


def test_metadata_scaler_uses_train_and_does_not_change_inputs():
    train = small_metadata()
    original = train.copy(deep=True)
    test = train.iloc[[1]].copy()
    test["description_chars"] = 10000.
    x_train, x_test, scaler = encode_metadata_fold(train, test)
    assert x_train.shape == (2, 9) and x_test.shape == (1, 9)
    np.testing.assert_allclose(x_train, np.tile([-1., 1.], (9, 1)).T)
    assert scaler.mean_[0] == pytest.approx(np.log(2) / 2)
    assert x_test[0, 0] == pytest.approx((np.log1p(10000) - np.log(2) / 2) / (np.log(2) / 2))
    pd.testing.assert_frame_equal(train, original)
    np.testing.assert_array_equal(metadata_values(test), metadata_values(test.assign(outcome="changed")))


@pytest.mark.parametrize("column,value", [("description_words", np.nan), ("tagline_chars", -1),
                                         ("video_link_present", 2)])
def test_invalid_metadata_is_not_silently_imputed(column, value):
    frame = small_metadata()
    frame.loc[0, column] = value
    with pytest.raises(ValueError):
        metadata_values(frame)
