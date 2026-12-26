"""Seeds, run.json, saved predictions, and the held-out benchmark, on a small made-up data set."""
import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest
import tensorflow as tf

import config as params
import train
from benchmark import data as bench_data
from benchmark import results as bench_results
from benchmark.predictor import TFLiteDigitPredictor
from utils import multi_source_loader as loader
from utils.predictions import FAILED, accuracy_summary, output_type, predicted_classes, tflite_scores
from utils.run_record import RunRecord
from utils.train_callbacks import PhaseLogger
from utils.train_checkpoint import add_missing_log_columns


def _write_source(root, name, files, weight=1.0, **extra):
    """files: {file name: (label, image seed)}"""
    images = root / name / "images"
    images.mkdir(parents=True)
    for file, (_, seed) in files.items():
        pixels = np.random.default_rng(seed).integers(0, 255, (32, 20, 3), dtype=np.uint8)
        cv2.imwrite(str(images / file), pixels)
    (root / name / "labels.txt").write_text("".join(f"{f}\t{y}\n" for f, (y, _) in files.items()))
    return {"name": name, "type": "label_file", "labels": "labels.txt", "path": str(root / name),
            "weight": weight, **extra}


@pytest.fixture
def small_data(tmp_path, monkeypatch):
    main = {f"{i % 10}.0_main{i}x.png": (i % 10, i) for i in range(300)}
    other = {f"{i % 10}.0_other{i}x.png": (i % 10, 1000 + i) for i in range(60)}
    copies = {f"{i % 10}.0_other{i}x_000_aug_1.png": (i % 10, 2000 + i) for i in range(60)}
    copies.update({f"{i % 10}.0_main{i}x_000_aug_1.png": (i % 10, 3000 + i) for i in range(60)})
    copies.update({f"{i % 10}.0_main{i}x_mixup_1.png": (i % 10, 4000 + i) for i in range(20)})
    sources = [_write_source(tmp_path, "main", main, weight=0.8),
               _write_source(tmp_path, "other", other, weight=2.0),
               _write_source(tmp_path, "copies", copies, is_synthetic=True)]
    monkeypatch.chdir(tmp_path)
    for name, value in {"DATA_SOURCES": sources, "DATASET_CACHE_DIR": str(tmp_path / "cache"),
                        "EXCLUDE_SOURCES": [], "NB_CLASSES": 10, "INPUT_CHANNELS": 3,
                        "TRAINING_PERCENTAGE": 1.0}.items():
        monkeypatch.setattr(params, name, value)
    params.update_derived_parameters()
    monkeypatch.setattr(bench_data, "_held_out", None)
    loader.clear_cache()
    yield tmp_path
    loader.clear_cache()
    monkeypatch.undo()
    params.update_derived_parameters()


def _fresh_split(seed, cache_dir):
    params.DATASET_CACHE_DIR = str(cache_dir)
    loader.clear_cache()
    np.random.seed(seed)
    loader.get_data_splits()
    return {k: [f"{s}/{n}" for n, s in zip(*loader.get_last_split(k)[2:])] for k in ("train", "val", "test")}


def test_images_and_split_do_not_follow_the_training_seed(small_data):
    built = _fresh_split(1, small_data / "a")
    assert built == _fresh_split(2, small_data / "b")       # another seed, rebuilt from the files
    assert built == _fresh_split(3, small_data / "a")       # read back from the cache
    images, labels, names, _ = loader.get_last_split("test")
    for image, label, name in zip(images, labels, names):   # names stay in line with the images
        source = "other" if "other" in name else "main"
        np.testing.assert_array_equal(image, cv2.imread(str(small_data / source / "images" / name)))
        assert int(name[0]) == label


def test_train_only_source_is_never_evaluated(small_data, monkeypatch):
    before = _fresh_split(0, small_data / "a")
    guessed = {f"{i % 10}.0_zguess{i}x.png": (i % 10, 5000 + i) for i in range(60)}
    guessed.update({f"{i % 10}.0_zsame{i}x.png": (i % 10, i) for i in range(300)})   # pixels of "main"
    source = _write_source(small_data, "guessed", guessed, train_only=True)
    monkeypatch.setattr(params, "DATA_SOURCES", params.DATA_SOURCES + [source])
    after = _fresh_split(0, small_data / "b")

    for split in ("val", "test"):
        assert sorted(after[split]) == sorted(before[split])
    trained = {n.split("/")[1].split("_")[1] for n in after["train"] if n.startswith("guessed/")}
    held_out = {n.split("_")[1] for n in after["val"] + after["test"] if n.startswith("main/")}
    assert {f"zguess{i}x.png" for i in range(60)} <= trained
    assert held_out and not {n.replace("main", "zsame") for n in held_out} & trained


def test_only_the_100_class_labels_of_the_public_sets_are_train_only():
    code = "import config; print('RESULT', *(s['name'] for s in config.DATA_SOURCES if s.get('train_only')))"
    for classes, expected in (("10", []), ("100", ["dryad_wordwheel", "scut_wmn", "ufpr_amr"])):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8",
                             env={**os.environ, "DIGIT_NB_CLASSES": classes, "PYTHONIOENCODING": "utf-8"},
                             cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), check=True).stdout
        assert [line.split()[1:] for line in out.splitlines() if line.startswith("RESULT")] == [expected]


def test_loading_data_leaves_the_global_seed_alone(small_data):
    _fresh_split(0, small_data / "a")                       # fill the cache
    draws = []
    for seed in (1, 2):
        _fresh_split(seed, small_data / "a")
        draws.append(np.random.rand())
    assert draws[0] != draws[1]


def test_training_seed_sets_the_weights():
    def weights(seed):
        train.set_all_seeds(seed)
        layer = tf.keras.layers.Dense(4)
        layer.build((None, 3))
        return layer.get_weights()[0]

    np.testing.assert_array_equal(weights(1), weights(1))
    assert not np.array_equal(weights(1), weights(2))


def test_excluded_source_leaves_with_its_copies(small_data, monkeypatch):
    before = _fresh_split(0, small_data / "a")
    monkeypatch.setattr(params, "EXCLUDE_SOURCES", ["other"])
    after = _fresh_split(0, small_data / "a")
    for split in after:
        assert not [n for n in after[split] if "other" in n or "_mixup_" in n]
        assert after[split] == [n for n in before[split] if "other" not in n and "_mixup_" not in n]
    unseen = list(loader.get_last_split("unseen")[2])
    assert len(unseen) == 60 and all("other" in n and "_aug" not in n for n in unseen)   # each file once

    monkeypatch.setattr(params, "EXCLUDE_SOURCES", ["nonsense"])
    with pytest.raises(ValueError, match="nonsense"):
        loader.get_data_splits()


def test_accuracy_counts_tenths_as_integers():
    # exact, one tenth off (3.0 vs 2.9), wrap (9.9 vs 0.0), two tenths off, failed on 9.9
    summary = accuracy_summary([42, 30, 99, 10, 99], [42, 29, 0, 12, FAILED], 100)
    assert summary == {"images": 5, "exact": 0.2, "within_tenth": 0.6, "failed": 1}
    assert accuracy_summary([9, 9], [FAILED, 0], 10)["within_tenth"] == 0.0


def test_new_runs_never_share_a_folder(tmp_path):
    first = train.new_output_dir(str(tmp_path / "run"))
    second = train.new_output_dir(str(tmp_path / "run"))
    assert first != second and os.path.isdir(second)


def test_run_record_survives_a_crash(tmp_path, monkeypatch):
    monkeypatch.setattr(params, "TRAINING_SEED", 7)
    RunRecord(str(tmp_path))                                # nothing else is ever called
    record = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "running"
    assert record["training_seed"] == 7 and record["split_seed"] == params.SHUFFLE_SEED
    assert record["settings"]["BATCH_SIZE"] == params.BATCH_SIZE
    assert record["code_sha256"] and record["versions"]["tensorflow"] == tf.__version__


def test_log_has_the_phase_each_epoch_was_trained_with(tmp_path):
    class Focal(tf.keras.callbacks.Callback):
        gammas, current_gamma = [1.0, 2.0], 0.0

        def on_epoch_end(self, epoch, logs=None):
            self.current_gamma = 1.0

    class Schedule(tf.keras.callbacks.Callback):
        current_phase = 0

        def on_epoch_end(self, epoch, logs=None):
            self.current_phase += 1

    log = tmp_path / "training_log.csv"
    model = tf.keras.Sequential([tf.keras.Input((2,)), tf.keras.layers.Dense(1)])
    model.compile(loss="mse")
    callbacks = []
    callbacks += [PhaseLogger(callbacks), tf.keras.callbacks.CSVLogger(str(log)), Focal(), Schedule()]
    model.fit(np.ones((4, 2)), np.ones(4), epochs=2, callbacks=callbacks, verbose=0)

    rows = list(csv.DictReader(log.open()))
    assert [float(r["focal_gamma"]) for r in rows] == [0.0, 1.0]
    assert [float(r["loss_phase"]) for r in rows] == [0.0, 1.0]
    assert [float(r["lr_phase"]) for r in rows] == [0.0, 1.0]


def test_older_log_gets_the_new_columns(tmp_path):
    log = tmp_path / "training_log.csv"
    log.write_text("epoch,accuracy,loss,val_loss\n0,0.5,1.0,1.1\n")
    add_missing_log_columns(str(log), PhaseLogger.COLUMNS)
    with log.open(newline="") as f:
        header, row = list(csv.reader(f))
    assert header == ["epoch"] + sorted(["accuracy", "loss", "val_loss", *PhaseLogger.COLUMNS])
    assert dict(zip(header, row))["val_loss"] == "1.1" and dict(zip(header, row))["lr_phase"] == "NA"


@pytest.fixture
def quick_training(small_data, monkeypatch):
    for name, value in {"MODEL_ARCHITECTURE": "digit_recognizer_v3", "EPOCHS": 1, "USE_TQT_PIPELINE": False,
                        "ESP_DL_QUANTIZE": False, "USE_QAT": False, "QUANTIZE_MODEL": True,
                        "USE_LOGITS": False, "TRAINING_SEED": 5}.items():
        monkeypatch.setattr(params, name, value)
    import config.models
    monkeypatch.setattr(config.models, "MODEL_ARCHITECTURE", "digit_recognizer_v3")
    monkeypatch.setattr(train, "MLFLOW_AVAILABLE", False)
    return small_data


def _only_run(folder):
    return next((folder / "exported_models").glob("*/*/run.json")).parent


@pytest.mark.parametrize("logits", [False, True], ids=["softmax", "logits"])
def test_training_then_held_out_benchmark(quick_training, monkeypatch, logits):
    monkeypatch.setattr(params, "USE_LOGITS", logits)
    model, _, out = train.train_model(full_analysis=False, no_cleanup=True)
    assert model is not None
    out = _only_run(quick_training)
    assert ("LOGITS" if logits else "SOFTMAX") in out.name
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "completed" and record["training_seed"] == 5
    assert record["epochs_run"] == 1 and record["best_epoch"] == 0
    assert "focal_gamma" in (out / "training_log.csv").read_text().splitlines()[0]

    with np.load(out / "predictions_test.npz") as f:
        saved = {k: f[k] for k in f.files}
    images, labels, names, sources = loader.get_last_split("test")
    np.testing.assert_array_equal(saved["name"], names)
    np.testing.assert_array_equal(saved["source"], sources)
    assert saved["scores_float"].shape == saved["scores_uint8"].shape == (len(images), 10)
    assert str(saved["output"]) == ("logits" if logits else "softmax")
    sums = saved["scores_float"].sum(axis=1)                # raw output: logits do not sum to 1
    assert np.allclose(sums, 1.0, atol=1e-3) != logits
    quantized = accuracy_summary(labels, predicted_classes(saved["scores_uint8"]), 10)
    assert record["results"]["test"]["tflite"] == quantized

    # The benchmark sees the same images, gives the same scores twice, and knows the split
    tflite = str(out / record["results"]["tflite_file"])
    np.testing.assert_array_equal(tflite_scores(tflite, images), saved["scores_uint8"])
    target = quick_training / "bench.npz"
    result = bench_results.test_model_on_dataset(tflite, split="test", simulate_esp32=True,
                                                 predictions_path=str(target))
    with np.load(target) as f:
        np.testing.assert_array_equal(f["scores_uint8"], saved["scores_uint8"])
        assert str(f["output"]) == str(saved["output"])
        assert "scores_float" not in f.files                # no float file was run
    assert result[1] == len(images)
    assert result[-1] == {"float32": None, "uint8": quantized, "same_split": True}

    # A failed inference is a wrong answer, also for a true 9 (the dial wraps from -1 to 9)
    monkeypatch.setattr(bench_results.TFLiteDigitPredictor, "predict", lambda *a, **k: (-1, 0.0, None))
    failed = bench_results.test_model_on_dataset(tflite, split="test")
    assert failed[0] == 0.0 and failed[1] == len(images) == len(failed[4])
    assert failed[-1]["uint8"]["failed"] == len(images)


def _tflite(model, path):
    """uint8 file of a Keras model, calibrated on random pixels."""
    pixels = np.random.default_rng(0).random((50, 1, *model.input_shape[1:]), dtype=np.float32)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = lambda: ([p] for p in pixels)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = converter.inference_output_type = tf.uint8
    path.write_bytes(converter.convert())
    return str(path)


def test_completed_run_removes_leftovers(quick_training):
    model, _, _ = train.train_model(full_analysis=False)
    assert model is not None
    out = _only_run(quick_training)
    for name in ("training_state.json", "training_state_optimizer.npy", "assets", "variables",
                 "tensorboard_logs"):
        assert not (out / name).exists(), name
    assert not list(out.glob("predictions_*.npz"))
    assert (out / "best_model.keras").exists() and (out / "training_log.csv").exists()


def test_softmax_and_logits_are_a_fair_pair(quick_training, monkeypatch):
    """Same seed: same start and same loss, so only the output differs between the two."""
    from models import compile_model, create_model

    images = np.random.default_rng(1).integers(0, 255, (40, *params.INPUT_SHAPE), dtype=np.uint8)
    labels = np.arange(40) % 10
    x = images.astype(np.float32) / 255.0
    models, losses, quantized = [], [], []
    for logits in (False, True):
        monkeypatch.setattr(params, "USE_LOGITS", logits)
        train.set_all_seeds(3)
        model = compile_model(create_model())
        models.append(model)
        losses.append(float(model.loss(labels, model(x, training=False))))
        quantized.append(TFLiteDigitPredictor(_tflite(model, quick_training / f"{logits}.tflite")))

    for a, b in zip(models[0].get_weights(), models[1].get_weights()):
        np.testing.assert_array_equal(a, b)
    probabilities, scores = (m.predict(x, verbose=0) for m in models)
    np.testing.assert_allclose(tf.nn.softmax(scores), probabilities, atol=1e-5)
    assert losses[0] == pytest.approx(losses[1], rel=1e-3)

    # The predictor turns logits into probabilities and keeps the raw output
    _, confidence, vector = quantized[1].predict_esp32(images[0])
    np.testing.assert_allclose(vector, tf.nn.softmax(quantized[1].last_scores), atol=1e-6)
    assert confidence == pytest.approx(vector.max())
    assert confidence == pytest.approx(quantized[0].predict_esp32(images[0])[1], abs=0.05)


def test_failed_tflite_evaluation_fails_the_run(quick_training, monkeypatch):
    monkeypatch.setattr(train, "analyze_quantization_impact", lambda *a, **k: None)
    assert train.train_model(full_analysis=False) == (None, None, None)
    out = _only_run(quick_training)
    record = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "failed" and "TFLite" in record["error"]
    assert "0.0000" not in [l.split()[-1] for l in (out / "training_config.txt").read_text(
        encoding="utf-8").splitlines() if "TFLite)" in l]


def test_failed_deployment_export_fails_the_run(quick_training, monkeypatch):
    real_run = train.subprocess.run

    def run(cmd, *args, **kwargs):
        if "quantize_espdl.py" in cmd:
            raise train.subprocess.CalledProcessError(1, cmd)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(params, "USE_TQT_PIPELINE", True)
    monkeypatch.setattr(train, "export_keras_to_onnx", lambda *a, **k: True)
    monkeypatch.setattr(train.subprocess, "run", run)
    assert train.train_model(full_analysis=False) == (None, None, None)
    record = json.loads((_only_run(quick_training) / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "failed" and "export failed with exit code 1" in record["error"]


def test_output_type_needs_rows_that_sum_to_one():
    failed = [np.nan] * 10
    one_hot = np.eye(10, dtype=np.float32)
    assert output_type(one_hot) == "softmax"
    assert output_type(np.vstack([one_hot, [failed]])) == "softmax"
    assert output_type(np.full((3, 10), 0.2)) == "logits"      # in range, but sums to 2
    assert output_type(np.full((3, 10), 0.1015625)) == "softmax"   # uint8 rounding
    assert output_type([[4.0, -2.0], [1.0, 0.0]]) == "logits"
    assert output_type([failed, failed]) == "unknown"
