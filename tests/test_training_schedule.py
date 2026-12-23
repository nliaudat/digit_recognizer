"""Regression tests: averaged weights, phase switches, quantization flags and MLflow runs."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf

import config as params
import config.quantization
import train
from config.validation import validate_quantization_flags, validate_quantization_parameters
from utils.losses import DynamicSparseFocalLoss
from utils.train_callbacks import create_callbacks
from utils.train_helpers import DynamicLRProxy, DynamicSchedulerController, IntelligentFocalLossController


def _model(use_ema=True):
    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(3, activation="softmax")])
    model.compile(optimizer=tf.keras.optimizers.SGD(0.5, use_ema=use_ema, ema_momentum=0.9),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


class _Spy(tf.keras.callbacks.Callback):
    """Track the average independently, and record what validation and other callbacks see."""

    def __init__(self):
        super().__init__()
        self.average, self.validated, self.at_epoch_end = None, [], []

    def on_train_begin(self, logs=None):
        self.average = [np.zeros_like(w) for w in self.model.get_weights()]

    def on_train_batch_end(self, batch, logs=None):
        step = int(self.model.optimizer.iterations.numpy())
        momentum = 0.9 if step > 1 else 0.0      # Keras starts the average at the first step
        self.average = [momentum * a + (1 - momentum) * w
                        for a, w in zip(self.average, self.model.get_weights())]

    def on_test_batch_begin(self, batch, logs=None):
        self.validated.append((self.model.get_weights(), self.average))

    def on_epoch_end(self, epoch, logs=None):
        self.at_epoch_end.append((self.model.get_weights(), self.average))


def _assert_same(weights, expected):
    for w, e in zip(weights, expected):
        np.testing.assert_allclose(w, e, atol=1e-5)


@pytest.mark.parametrize("use_ema", [True, False])
@pytest.mark.parametrize("patience", [1, 50])          # stopped early, and run to the end
def test_averaged_weights_are_validated_saved_and_kept(tmp_path, monkeypatch, use_ema, patience):
    for name, value in (("USE_EMA", True), ("USE_EARLY_STOPPING", True), ("RESTORE_BEST_WEIGHTS", True),
                        ("EARLY_STOPPING_PATIENCE", patience), ("EARLY_STOPPING_MONITOR", "val_accuracy"),
                        ("USE_DATA_AUGMENTATION", False), ("CHECKPOINT_FREQUENCY", 1),
                        ("LOSS_TYPE", "sparse_categorical_crossentropy"), ("USE_DYNAMIC_SCHEDULER", False)):
        monkeypatch.setattr(params, name, value)
    manager = SimpleNamespace(debug=False, best_accuracy=0.0, save_best_model=lambda *a, **k: None,
                              save_trainable_checkpoint=lambda *a, **k: None)
    monitor = SimpleNamespace(update=lambda *a, **k: None, on_epoch_end=lambda *a, **k: None)
    callbacks = create_callbacks(str(tmp_path), manager, None, 6, monitor)
    kept = [c for c in callbacks if type(c).__name__ in
            ("EMAWeights", "EarlyStopping", "ModelCheckpoint", "StateCheckpointCallback")]
    assert [type(c).__name__ for c in kept] == [
        "EMAWeights", "EarlyStopping", "ModelCheckpoint", "StateCheckpointCallback"]

    rng = np.random.default_rng(0)
    x, y = rng.random((32, 4)).astype("float32"), rng.integers(0, 3, 32)
    model, spy = _model(use_ema), _Spy()
    history = model.fit(x, y, validation_data=(x, y), epochs=6, batch_size=8, verbose=0,
                        callbacks=kept + [spy])
    best = int(np.argmax(history.history["val_accuracy"]))

    if use_ema:
        for seen, average in spy.validated + spy.at_epoch_end:
            _assert_same(seen, average)
        saved = np.load(tmp_path / "training_state_optimizer.npy", allow_pickle=True)
        assert json.loads((tmp_path / "training_state.json").read_text())["optimizer_weights_file"]
        # The resume file must hold the averages, not the raw weights swapped out of the model
        kernel = spy.average[0]
        assert any(v.shape == kernel.shape and np.allclose(v, kernel, atol=1e-5) for v in saved)
    _assert_same(model.get_weights(), spy.at_epoch_end[best][0])
    _assert_same(tf.keras.models.load_model(tmp_path / "best_model.keras").get_weights(),
                 spy.at_epoch_end[best][0])


# Validation accuracy levels off at 0.96, as the 10-class runs do: no threshold is ever reached
PLATEAU = [0.90, 0.94, 0.95, 0.96] + [0.96] * 40
