"""Regression tests: training-time TFLite conversion and the files of the export suite."""

from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf

import quantize_espdl
import utils.train_modelmanager as modelmanager
from quantize_espdl import has_quantized_div


def _model_with_div():
    inputs = tf.keras.layers.Input((4,), batch_size=1)
    outputs = tf.keras.layers.Lambda(lambda x: x / (tf.reduce_max(x, axis=1, keepdims=True) + 0.1))(inputs)
    return tf.keras.Model(inputs, outputs)


def _calibration():
    rng = np.random.default_rng(0)
    for _ in range(20):
        yield [rng.random((1, 4)).astype(np.float32)]


@pytest.mark.parametrize("method", ["_convert_standard_quantized", "_convert_qat_model"])
@pytest.mark.parametrize("uint8_io", [True, False])
def test_training_conversion_keeps_div_in_float(tmp_path, monkeypatch, method, uint8_io):
    monkeypatch.setattr(modelmanager.params, "USE_TFLITE_BUILTINS_INT8_ONLY", False)
    monkeypatch.setattr(modelmanager.params, "USE_TFLITE_BUILTINS_UINT8_ONLY", uint8_io)
    manager = modelmanager.TFLiteModelManager(str(tmp_path))

    blob, _ = getattr(manager, method)(_model_with_div(), "m.tflite", _calibration)

    assert not has_quantized_div(blob)
    interpreter = tf.lite.Interpreter(model_content=blob)
    expected = np.uint8 if uint8_io else np.float32
    assert interpreter.get_input_details()[0]["dtype"] == expected
    assert interpreter.get_output_details()[0]["dtype"] == expected
