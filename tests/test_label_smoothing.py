import numpy as np
import pytest
import tensorflow as tf

import config as params
import tuner
from models import compile_model
from models.model_factory import _compile_multihead_model
from utils.losses import SmoothedSparseCategoricalCrossentropy, sparse_crossentropy

X = np.random.rand(12, 4).astype("float32")
Y = np.arange(12) % 3


def _tiny_model():
    return tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(3, activation="softmax")])


@pytest.mark.parametrize("from_logits", [False, True])
def test_matches_keras_on_one_hot_labels(from_logits):
    predictions = tf.constant([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    expected = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1, from_logits=from_logits)(
        tf.one_hot([0, 1], 3), predictions)
    for labels in ([0, 1], [[0], [1]]):
        actual = sparse_crossentropy(0.1, from_logits)(tf.constant(labels), predictions)
        np.testing.assert_allclose(actual, expected, rtol=1e-6)
    assert isinstance(sparse_crossentropy(0.0), tf.keras.losses.SparseCategoricalCrossentropy)


def test_no_focal_loss_run_compiles_trains_and_reloads(tmp_path, monkeypatch):
    monkeypatch.setattr(params, "LOSS_TYPE", "sparse_categorical_crossentropy")
    monkeypatch.setattr(params, "LABEL_SMOOTHING", 0.05)

    model = compile_model(_tiny_model())
    assert isinstance(model.loss, SmoothedSparseCategoricalCrossentropy)
    history = model.fit(X, Y, epochs=1, verbose=0)
    assert np.isfinite(history.history["loss"][0])
    assert "accuracy" in history.history

    model.save(tmp_path / "m.keras")
    reloaded = tf.keras.models.load_model(tmp_path / "m.keras")
    assert reloaded.loss.label_smoothing == 0.05


def test_tuner_trial_without_focal_loss(monkeypatch):
    monkeypatch.setattr(tuner, "create_model", _tiny_model)
    trial = tuner.SimpleGuaranteedTuner.__new__(tuner.SimpleGuaranteedTuner)
    trial.checkpoint_path = None
    for smoothing in (0.0, 0.03):
        model = trial._build_model_with_config("adam", 1e-3, 32, gamma=0.0, label_smoothing=smoothing)
        model.fit(X, Y, epochs=1, verbose=0)


def test_heads_keep_the_loss_they_are_given():
    inputs = tf.keras.Input((4,))
    model = tf.keras.Model(inputs, [tf.keras.layers.Dense(10, activation="softmax", name=name)(inputs)
                                    for name in ("tens_probs", "units_probs")])
    loss = sparse_crossentropy(0.05)
    _compile_multihead_model(model, tf.keras.optimizers.Adam(), resolved_loss=loss)
    assert model.loss == {"tens_probs": loss, "units_probs": loss}
