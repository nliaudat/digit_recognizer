import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import tensorflow as tf

import predict
from benchmark.data import _decode_bench_image, load_image_from_path
from utils.multi_source_loader import MultiSourceDataLoader

BLUE = [255, 0, 0]  # OpenCV order: B, G, R


@pytest.fixture
def blue_png(tmp_path):
    path = tmp_path / "blue.png"
    cv2.imwrite(str(path), np.full((32, 20, 3), BLUE, np.uint8))
    return str(path)


def test_every_loader_keeps_the_training_channel_order(blue_png, tmp_path, monkeypatch):
    trained_on = MultiSourceDataLoader._decode_image(None, blue_png, 0, 32, 20, False)[0]
    assert trained_on[0, 0].tolist() == BLUE

    # predict.py picks its random image under this folder
    monkeypatch.setattr(predict.params, "DATA_SOURCES",
                        [{"path": str(tmp_path), "type": "folder_structure"}], raising=False)
    loaded = [
        _decode_bench_image(blue_png, 0, "blue", 32, 20, False)[0],
        load_image_from_path(blue_png, 3),
        predict.load_image_from_path(blue_png, 3),
        predict.load_random_image_from_dataset(3),
    ]
    for image in loaded:
        np.testing.assert_array_equal(image, trained_on)


def test_fine_tuning_loads_the_training_channel_order(blue_png, tmp_path):
    # fine-tune.py has a dash in its name, so it cannot be imported with "import"
    fine_tune = importlib.import_module("fine-tune")
    loader = next(cls for cls in vars(fine_tune).values()
                  if isinstance(cls, type) and hasattr(cls, "load_images_from_folder"))
    folder = tmp_path / "3"
    folder.mkdir()
    (folder / "blue.png").write_bytes((tmp_path / "blue.png").read_bytes())

    images, labels, _ = loader.load_images_from_folder(None, str(folder))
    assert labels == [3]
    np.testing.assert_allclose(images[0][0, 0], np.array(BLUE) / 255.0)


def test_fine_tuning_runs_to_the_end(tmp_path, monkeypatch):
    fine_tune = importlib.import_module("fine-tune")
    x = np.random.randint(0, 256, (64, 32, 20, 3), np.uint8)
    y = np.arange(64) % 10
    monkeypatch.setattr(fine_tune, "get_data_splits", lambda: ((x, y), (x, y), (x, y)))
    monkeypatch.setattr(fine_tune.params, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(fine_tune.params, "DATA_SOURCES", [])
    monkeypatch.setattr(fine_tune.params, "EPOCHS", 1)
    monkeypatch.chdir(tmp_path)

    def tiny_model(self, model_path=None):
        model = tf.keras.Sequential([tf.keras.Input((32, 20, 3)), tf.keras.layers.Conv2D(4, 3),
                                     tf.keras.layers.GlobalAveragePooling2D(),
                                     tf.keras.layers.Dense(10, activation="softmax")])
        model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    monkeypatch.setattr(fine_tune.FineTuneManager, "load_pretrained_model", tiny_model)
    _, _, out_dir = fine_tune.fine_tune_model(data_ratio=1.0)

    names = {p.name for p in Path(out_dir).iterdir()}
    assert {"fine_tuned_quantized.tflite", "fine_tuned_float.tflite"} <= names
