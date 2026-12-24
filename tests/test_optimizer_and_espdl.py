"""Regression tests: AdamW is really used, and a failed ESP-DL export says so."""

import subprocess
import sys

import numpy as np
import pytest
import tensorflow as tf

import config as params
import quantize_espdl
from models import model_factory


def test_adamw_is_not_replaced_by_adam(monkeypatch):
    monkeypatch.setattr(params, "OPTIMIZER_TYPE", "adamw")
    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(params.NB_CLASSES)])
    model_factory.compile_model(model)
    assert type(model.optimizer).__name__ == "AdamW"
    assert model.optimizer.weight_decay == pytest.approx(params.ADAMW_WEIGHT_DECAY)


def test_full_distillation_run_passes_the_teacher_colour(monkeypatch):
    import train_distill
    seen = {}

    class Stop(Exception):
        pass

    def pipeline(**kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(train_distill, "run_distillation_pipeline", pipeline)
    monkeypatch.setattr(sys, "argv", ["train_distill.py", "--color", "gray", "--teacher-color", "rgb"])
    with pytest.raises(Stop):
        train_distill.main()
    assert seen["teacher_color"] == "rgb"


@pytest.mark.parametrize("outcome", [["m.tflite"], RuntimeError("suite broke")])
def test_failed_tflite_export_fails_the_run(tmp_path, monkeypatch, capsys, outcome):
    channels, height, width = params.INPUT_CHANNELS, params.INPUT_HEIGHT, params.INPUT_WIDTH
    images = np.zeros((20, height, width, channels), "uint8")

    def worker(*args, **kwargs):
        (tmp_path / "m_esp32.espdl").write_bytes(b"new")

    def suite(*args):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(quantize_espdl, "get_data_splits", lambda: ((images, None), None, None))
    monkeypatch.setattr(quantize_espdl, "validate_model_for_tqt", lambda path: True)
    monkeypatch.setattr(quantize_espdl.subprocess, "check_call", worker)
    monkeypatch.setattr(quantize_espdl, "tflite_suite_export", suite)
    monkeypatch.setattr(sys, "argv", [
        "quantize_espdl.py", "--model", "m", "--output", str(tmp_path), "--skip_onnx_export", "--target", "esp32",
        "--classes", str(params.NB_CLASSES), "--color", "gray" if channels == 1 else "rgb", "--calib_steps", "10",
        "--tflite"])
    with pytest.raises(SystemExit) as stop:
        quantize_espdl.main()
    assert stop.value.code == 1
    assert "Export complete" not in capsys.readouterr().out


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("worker", 300),
                                   subprocess.CalledProcessError(1, "worker")])
def test_failed_quantization_is_not_reported_as_complete(tmp_path, monkeypatch, capsys, error):
    channels, height, width = params.INPUT_CHANNELS, params.INPUT_HEIGHT, params.INPUT_WIDTH
    images = np.zeros((20, height, width, channels), "uint8")
    old = tmp_path / "m_esp32.espdl"
    old.write_bytes(b"from an earlier run")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(quantize_espdl, "get_data_splits", lambda: ((images, None), None, None))
    monkeypatch.setattr(quantize_espdl, "validate_model_for_tqt", lambda path: True)
    monkeypatch.setattr(quantize_espdl.subprocess, "check_call", fail)
    monkeypatch.setattr(quantize_espdl.time, "sleep", lambda s: None)
    suite = []
    monkeypatch.setattr(quantize_espdl, "tflite_suite_export", lambda *a: suite.append(a))
    monkeypatch.setattr(sys, "argv", [
        "quantize_espdl.py", "--model", "m", "--output", str(tmp_path), "--skip_onnx_export", "--target", "esp32",
        "--classes", str(params.NB_CLASSES), "--color", "gray" if channels == 1 else "rgb", "--calib_steps", "10"])
    with pytest.raises(SystemExit) as stop:
        quantize_espdl.main()
    assert stop.value.code == 1
    assert "Export complete" not in capsys.readouterr().out
    assert not suite
    assert [p.name for p in tmp_path.iterdir()] == [old.name]       # no temporary files


def test_calibration_images_are_the_same_in_every_run():
    images = np.arange(1000)
    first, second = (quantize_espdl.get_progressive_calibration_data(images, 50) for _ in range(2))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("chip", ["esp32", "esp32s3", "esp32p4"])
def test_every_chip_gets_an_integer_model(chip):
    from esp_ppq.api.espdl_interface import get_target_platform
    platform = get_target_platform(quantize_espdl.esp_ppq_target(chip), 8)
    assert platform.name.endswith("INT8"), platform


def test_unknown_chip_is_refused():
    with pytest.raises(ValueError):
        quantize_espdl.esp_ppq_target("esp32c3")
