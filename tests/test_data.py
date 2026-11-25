import numpy as np
from fintailflow.data.ff10 import make_windows
from fintailflow.training import window_split_stops

def test_make_windows_preserves_time_order():
    x, y = make_windows(np.arange(20).reshape(10, 2), window=3)
    assert x.shape == (7, 3, 2); assert y.shape == (7, 2); assert np.array_equal(y[0], [6, 7])


def test_horizon_split_stops_keep_complete_targets_inside_splits():
    train_stop, validation_stop = window_split_stops(
        train_rows=100,
        validation_end=140,
        window=10,
        horizon=5,
    )
    assert train_stop == 86
    assert validation_stop == 126
    last_train_target_origin = 10 + train_stop - 1
    assert last_train_target_origin + 5 - 1 == 99
