"""export_tflite.py must load a distiller file's trained student, or fail."""

import numpy as np
import pytest
import tensorflow as tf

import config as params
from export_tflite import load_model_safe
from models.model_factory import create_model_by_name
from utils.distiller import ProgressiveDistiller

STUDENT = "digit_recognizer_v3"


@pytest.fixture
def distiller_file(tmp_path, monkeypatch):
    """A saved distiller, and what its student answers on a few images."""
    monkeypatch.setattr(params, "NB_CLASSES", 10)
    monkeypatch.setattr(params, "INPUT_CHANNELS", 3)
    shape = (params.INPUT_HEIGHT, params.INPUT_WIDTH, 3)
    tf.keras.utils.set_random_seed(1)
    student = create_model_by_name(STUDENT, num_classes=10, input_shape=shape)
    # Unlike a fresh model in every weight array, batch statistics and biases too
    student.set_weights([w * 1.5 + 0.05 for w in student.get_weights()])
    teacher = create_model_by_name("digit_recognizer_v4", num_classes=10, input_shape=shape)
    distiller = ProgressiveDistiller(student=student, teacher=teacher, total_epochs=2)
    distiller.compile(optimizer="adam", metrics=["accuracy"])
    x = np.random.default_rng(0).random((4, *shape)).astype("float32")
    distiller(x[:1])
    path = str(tmp_path / "best_model.keras")
    distiller.save(path)
    return path, x, student


def test_loads_the_trained_student(distiller_file):
    path, x, student = distiller_file
    loaded = load_model_safe(path, STUDENT, 10, "rgb")
    for expected, actual in zip(student.get_weights(), loaded.get_weights(), strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(loaded(x, training=False), student(x, training=False), atol=1e-6)


@pytest.mark.parametrize("model_name", ["digit_recognizer_v4", None])
def test_refuses_the_wrong_architecture(distiller_file, model_name):
    with pytest.raises(ValueError):
        load_model_safe(distiller_file[0], model_name, 10, "rgb")
