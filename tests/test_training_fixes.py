import json
import os

import numpy as np
import tensorflow as tf

import config as params
import train
from utils.cache import source_content_signature
from utils.train_checkpoint import restore_previous_run, save_training_state
from utils.train_modelmanager import TFLiteModelManager


def _tiny_model():
    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(3, activation="softmax")])
    model.compile(optimizer=tf.keras.optimizers.Nadam(1e-3, use_ema=True),
                  loss="sparse_categorical_crossentropy")
    return model


def test_best_accuracy_follows_every_improvement(tmp_path, monkeypatch):
    manager = TFLiteModelManager(str(tmp_path))
    converted = []
    monkeypatch.setattr(manager, "verify_model_for_conversion", lambda model: True)
    monkeypatch.setattr(manager, "save_as_tflite_enhanced",
                        lambda *a, **k: (converted.append(manager.best_accuracy), (b"", 0))[1])
    model = _tiny_model()

    for accuracy in (0.90, 0.95, 0.93):
        manager.save_best_model(model, accuracy)
    manager.save_trainable_checkpoint(model, 0.99, 15)

    assert manager.best_accuracy == 0.95
    assert converted == [0.90, 0.90, 0.95, 0.95]        # quantised + float, twice
    assert not (tmp_path / "best_model.keras").exists()


def test_resume_restores_log_and_optimizer(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    x, y = np.random.rand(8, 4).astype("float32"), np.arange(8) % 3
    trained = _tiny_model()
    trained.fit(x, y, batch_size=4, epochs=2, verbose=0)
    save_training_state(str(old / "training_state.json"), [], trained)
    (old / "training_log.csv").write_text("epoch,loss\n0,1.0\n1,0.9\n")

    fresh = _tiny_model()
    epoch = restore_previous_run(str(old), str(new), [], fresh)

    assert epoch == 2
    assert (new / "training_log.csv").read_text() == (old / "training_log.csv").read_text()
    for saved, restored in zip(trained.optimizer.variables, fresh.optimizer.variables):
        np.testing.assert_allclose(restored.numpy(), saved.numpy())
    fresh.fit(x, y, batch_size=4, epochs=1, verbose=0)   # training carries on
    assert int(fresh.optimizer.iterations.numpy()) == int(trained.optimizer.iterations.numpy()) + 2
    assert restore_previous_run(str(old), str(new), [], _tiny_model(), initial_epoch=7) == 7


def test_tuned_hyperparameters_reach_params(monkeypatch):
    for name in ("OPTIMIZER_TYPE", "LEARNING_RATE", "BATCH_SIZE", "DEFAULT_DROPOUT_RATE",
                 "LOSS_TYPE", "FOCAL_GAMMA", "FOCAL_ALPHA", "LABEL_SMOOTHING"):
        monkeypatch.setattr(params, name, getattr(params, name))
    best = {"optimizer": "adam", "learning_rate": 5e-4, "batch_size": 64,
            "gamma": 1.5, "alpha": 0.25, "label_smoothing": 0.03, "dropout_rate": 0.25}

    train.apply_tuned_hyperparameters(best)
    assert (params.OPTIMIZER_TYPE, params.LEARNING_RATE, params.BATCH_SIZE) == ("adam", 5e-4, 64)
    assert (params.LOSS_TYPE, params.FOCAL_GAMMA, params.FOCAL_ALPHA) == ("focal_loss", 1.5, 0.25)
    assert params.DEFAULT_DROPOUT_RATE == 0.25

    train.apply_tuned_hyperparameters({**best, "gamma": 0.0})
    assert params.LOSS_TYPE == "sparse_categorical_crossentropy"
    assert params.LABEL_SMOOTHING == 0.03


def test_saved_test_accuracy(tmp_path):
    (tmp_path / "training_config.json").write_text(json.dumps({"test_accuracy_keras": 0.987}))
    assert train._saved_test_accuracy(str(tmp_path)) == 0.987


def test_cache_signature_follows_the_data(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.jpg").write_bytes(b"one")
    labels = tmp_path / "labels.txt"
    labels.write_text("a.jpg\t1\n")
    source = [{"name": "s", "type": "label_file", "path": str(tmp_path), "labels": "labels.txt"}]

    first = source_content_signature(source)
    assert source_content_signature(source) == first
    labels.write_text("a.jpg\t2\n")                      # relabelled
    relabelled = source_content_signature(source)
    assert relabelled != first
    (images / "a.jpg").write_bytes(b"changed")           # image replaced
    assert source_content_signature(source) != relabelled
