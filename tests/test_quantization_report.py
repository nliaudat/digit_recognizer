import numpy as np
import tensorflow as tf

import config as params
from utils.quantization_analysis import QuantizationAnalyzer
from utils.train_analyse import analyze_quantization_impact, measure_tflite_inference_time


def _model_and_uint8_tflite(tmp_path):
    model = tf.keras.Sequential([tf.keras.Input((8, 8, 3))]
                                + [tf.keras.layers.Conv2D(4, 3, activation="relu") for _ in range(3)]
                                + [tf.keras.layers.Flatten(), tf.keras.layers.Dense(3, activation="softmax")])
    model.compile(loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    x = np.random.rand(20, 8, 8, 3).astype("float32")

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([x[i:i + 1]] for i in range(len(x)))
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8
    path = tmp_path / "tiny.tflite"
    path.write_bytes(converter.convert())
    return model, str(path), x, np.arange(20) % 3


def _report(results, tmp_path):
    analyzer = QuantizationAnalyzer()
    analyzer.analysis_results = results
    analyzer.generate_quantization_report(str(tmp_path))
    return (tmp_path / "quantization_analysis_report.txt").read_text(encoding="utf-8")


def test_report_holds_the_measured_values(tmp_path, monkeypatch):
    monkeypatch.delenv("TF_DETERMINISTIC_OPS", raising=False)
    monkeypatch.setattr(params, "ANALYSE_SAMPLES", None, raising=False)
    model, path, x, y = _model_and_uint8_tflite(tmp_path)

    results = analyze_quantization_impact(model, x, y, path)
    text = _report(results, tmp_path)

    assert f"Keras Model Size: {results['keras_size']:.1f} KB" in text
    assert f"TFLite Model Size: {results['tflite_size']:.1f} KB" in text
    assert "Is Valid Quantized Model: True" in text
    assert "not measured" not in text and "not checked" not in text
    assert measure_tflite_inference_time(path, x) > 0


def test_skipped_steps_are_not_reported_as_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("TF_DETERMINISTIC_OPS", "1")
    model, path, x, y = _model_and_uint8_tflite(tmp_path)

    text = _report(analyze_quantization_impact(model, x, y, path), tmp_path)
    assert "TFLite Inference Time: not measured" in text
    assert "0.00 ms" not in text

    text = _report({"keras_accuracy": 0.5}, tmp_path)
    assert "Keras Model Size: not measured" in text
    assert "STRUCTURAL VALIDATION:\n  not checked" in text
