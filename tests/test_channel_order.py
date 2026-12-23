
import cv2
import numpy as np
import pytest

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
