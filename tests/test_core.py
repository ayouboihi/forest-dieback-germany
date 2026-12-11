"""Fast unit tests for the parts of the pipeline that do not need network access."""
import numpy as np
import torch

from src import config as C
from src.features import _nd, masks_and_labels
from src.models import LSTMClassifier, Normalizer, add_deltas


def test_feature_and_class_lists():
    assert len(C.FEATURES) == 14
    assert C.CLASSES[0] == "no loss" and C.CLASSES[-1] == str(C.YEARS[-1])


def test_normalized_difference():
    a, b = np.array([0.4, 0.0]), np.array([0.1, 0.0])
    out = _nd(a, b)
    assert np.isclose(out[0], 0.6) and np.isnan(out[1])


def test_labels_and_forest_mask():
    ref = {
        "lossyear": np.array([[0, 12, 18, 25]]),     # none, lost 2012, lost 2018, lost 2025
        "treecover2000": np.array([[80, 80, 80, 10]]),
        "forest": np.array([[1, 1, 1, 1]]),
    }
    forest, label = masks_and_labels(ref)
    assert forest.tolist() == [[True, False, True, False]]   # 2012 loss and sparse cover excluded
    assert label.tolist() == [[0, 0, 1, 8]]


def test_deltas_are_relative_to_baseline():
    X = np.random.rand(5, len(C.YEARS), 14).astype("float32")
    Xd = add_deltas(X)
    assert Xd.shape == (5, len(C.YEARS), 18)
    assert np.allclose(Xd[:, 0, 14:], 0)


def test_lstm_forward_shape():
    X = add_deltas(np.random.rand(7, len(C.YEARS), 14).astype("float32"))
    norm = Normalizer(X)
    m = LSTMClassifier(18, len(C.CLASSES))
    out = m(torch.from_numpy(norm(X)))
    assert out.shape == (7, len(C.CLASSES))
