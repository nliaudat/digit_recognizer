"""Regression tests: training-time TFLite conversion and the files of the export suite."""

from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf

import quantize_espdl
import utils.train_modelmanager as modelmanager
from utils.tflite_div import has_quantized_div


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


def test_backup_calibration_has_the_training_range(tmp_path, monkeypatch):
    params = modelmanager.params
    # Inference preprocessing returns int8 here, which is not what the model was trained on
    for name, value in (("QUANTIZE_MODEL", True), ("ESP_DL_QUANTIZE", True), ("USE_QAT", False)):
        monkeypatch.setattr(params, name, value)
    manager = modelmanager.TFLiteModelManager(str(tmp_path))
    ramp = np.linspace(0, 255, int(np.prod(params.INPUT_SHAPE))).astype(np.uint8)
    manager.cached_x_train = np.stack([ramp.reshape(params.INPUT_SHAPE)] * 2)
    converters = []

    def stop_before_converting(converter, quantize=False):
        converters.append(converter)
        raise RuntimeError("stop")

    monkeypatch.setattr(manager, "_apply_xnnpack_fix", stop_before_converting)
    monkeypatch.setattr(manager, "save_as_tflite_simple_keras3", lambda *a, **k: (None, 0))
    manager._convert_standard_quantized(_model_with_div(), "m.tflite")

    samples = np.concatenate([s[0] for s in converters[0].representative_dataset()])
    assert samples.dtype == np.float32
    assert samples.min() == pytest.approx(0.0, abs=0.01)
    assert samples.max() == pytest.approx(1.0, abs=0.01)


def test_each_export_name_gets_the_matching_variant(tmp_path, monkeypatch):
    (tmp_path / "digit_recognizer_v24.tflite").write_text("written by train.py")

    def fake_convert(output_integer_quantized_tflite=False, **kwargs):
        suffixes = ["_dynamic_range_quant", "_float16", "_float32"]
        if output_integer_quantized_tflite:
            suffixes += ["_full_integer_quant", "_integer_quant"]
        for suffix in suffixes:
            (tmp_path / f"m{suffix}.tflite").write_text(suffix)

    (tmp_path / "m.onnx").write_text("onnx")
    monkeypatch.setattr(quantize_espdl.onnx2tf, "convert", fake_convert)
    quantize_espdl.tflite_suite_export(
        str(tmp_path / "m.onnx"), [tf.zeros((1, 3, 4, 4))],
        SimpleNamespace(target="esp32"), str(tmp_path / "m_esp32.espdl"))

    assert (tmp_path / "m_esp32_quantized_integer_quant_float32.tflite").read_text() == "_integer_quant"
    assert (tmp_path / "m_esp32_quantized_float32.tflite").read_text() == "_float32"
    assert (tmp_path / "m_float32.tflite").read_text() == "_float32"
    assert (tmp_path / "digit_recognizer_v24.tflite").read_text() == "written by train.py"


def test_failed_conversion_leaves_no_old_model(tmp_path, monkeypatch):
    names = ["m_quantized_integer_quant_uint8.tflite", "m_esp32_quantized_integer_quant_float32.tflite",
             "m_esp32_quantized_float32.tflite", "m_float32.tflite"]
    folders = [tmp_path, tmp_path / "full_models" / "tflite_micro"]
    folders[1].mkdir(parents=True)
    for folder in folders:
        for name in names:
            (folder / name).write_text("from an earlier run")
    (tmp_path / "m.onnx").write_text("onnx")

    def fail(**kwargs):
        raise RuntimeError("conversion broke")

    monkeypatch.setattr(quantize_espdl.onnx2tf, "convert", fail)
    failed = quantize_espdl.tflite_suite_export(
        str(tmp_path / "m.onnx"), [tf.zeros((1, 3, 4, 4))],
        SimpleNamespace(target="esp32"), str(tmp_path / "m_esp32.espdl"))

    assert sorted(failed) == sorted(names[:3])
    assert not [p for p in tmp_path.rglob("*.tflite")]
