"""The off-centre and blurred sets keep their labels and never reach validation or test."""
import importlib.util
import os

import cv2
import numpy as np
import pytest

import config as params
import train
from utils import multi_source_loader as loader
from utils.grouped_split import group_key, is_augmented

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "offcentre_blur", os.path.join(ROOT, "datasets", "tools", "generate_offcentre_blur_datasets.py"))
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


@pytest.fixture
def meter(tmp_path):
    images = tmp_path / "meter" / "images"
    images.mkdir(parents=True)
    names = [f"{i % 10}.0_wheel{i}x.png" for i in range(200)]
    for i, name in enumerate(names):
        pixels = np.random.default_rng(i).integers(0, 255, (64, 40, 3), dtype=np.uint8)
        cv2.imwrite(str(images / name), pixels)
    # labels that the file names do not show; every fourth image has no 100-class label
    ten = {n: (i + 3) % 10 for i, n in enumerate(names)}
    hundred = {n: ten[n] * 10 + 4 for i, n in enumerate(names) if i % 4}
    for classes, labels in ((10, ten), (100, hundred)):
        (tmp_path / "meter" / f"labels_{classes}.txt").write_text("".join(f"{n}\t{y}\n" for n, y in labels.items()))
    return tmp_path, ten, hundred


def _generate(root, out, **options):
    out.mkdir(exist_ok=True)
    weights = {10: {"meter": 1.0}, 100: {"meter": 1.0}}
    return {kind: tool.generate(kind, datasets=root, output_root=out, weights=weights, **options) for kind in tool.KINDS}


def test_labels_names_and_repeatability(meter):
    root, ten, hundred = meter
    counts = _generate(root, root / "a", total=120)
    assert counts == {kind: {10: {"meter": 120}, 100: {"meter": 120}} for kind in tool.KINDS}
    _generate(root, root / "b", total=120)
    for kind, (tag, _) in tool.KINDS.items():
        a, b = (root / x / f"static_augmentation_{kind}" for x in "ab")
        for classes, truth in ((10, ten), (100, hundred)):
            rows = tool.read_labels(a / f"labels_{classes}.txt")
            assert rows == tool.read_labels(a / f"labels_{classes}_shuffle.txt") and rows
            for name, label in rows.items():
                original = name.replace(f"_000_aug_{tag}.jpg", ".png")
                assert label == truth[original]
                assert is_augmented(name) and group_key(name) == group_key(original)
                assert (a / "images" / name).read_bytes() == (b / "images" / name).read_bytes()
                assert cv2.imread(str(a / "images" / name)).shape == (32, 20, 3)
        assert len(tool.read_labels(a / "labels_10.txt")) == len(tool.read_labels(a / "labels_100.txt")) == 120


def test_a_digit_moves_sideways_and_stays_at_its_height():
    image = np.zeros((96, 60, 3), np.uint8)
    image[30:66, 22:38] = 255
    moves = []
    for seed in range(50):
        y, x = np.nonzero(tool.off_centre(image, np.random.default_rng(seed))[..., 0] > 127)
        moves.append((abs(x.mean() - 9.5) / 20, abs(y.mean() - 15.5) / 32))
    sideways, height = np.array(moves).T
    assert 0.05 < sideways.min() and sideways.max() < 0.23
    assert height.max() < 0.05


def test_extra_sets_only_add_training_images(meter, monkeypatch):
    root, *_ = meter
    _generate(root, root, total=200)
    monkeypatch.chdir(root)
    source = {"type": "label_file", "labels": "labels_10.txt", "weight": 1.0}
    for name, value in {
        "DATA_SOURCES": [{**source, "name": "meter", "path": "meter"}],
        "EXTRA_SOURCES": [{**source, "name": n, "path": n, "is_synthetic": True}
                          for n in ("static_augmentation_off-centre", "static_augmentation_blur")],
        "DATASET_CACHE_DIR": str(root / "cache"), "EXCLUDE_SOURCES": [], "NB_CLASSES": 10,
        "INPUT_CHANNELS": 3, "TRAINING_PERCENTAGE": 1.0}.items():
        monkeypatch.setattr(params, name, value)
    params.update_derived_parameters()

    def split():
        loader.clear_cache()
        loader.get_data_splits()
        return {k: sorted(loader.get_last_split(k)[2]) for k in ("train", "val", "test")}

    try:
        before = split()
        train.add_extra_sources(["static_augmentation_off-centre", "static_augmentation_blur"])
        after = split()
        assert after["val"] == before["val"] and after["test"] == before["test"]
        added = [n for n in after["train"] if is_augmented(n)]
        assert len(added) == 2 * len(before["train"])       # none of a held-out original
        assert {group_key(n) for n in added} == {group_key(n) for n in before["train"]}

        params.EXTRA_SOURCES[0]["path"] = "missing"
        with pytest.raises(SystemExit, match="Generate it first"):
            train.add_extra_sources(["static_augmentation_off-centre"])
    finally:
        loader.clear_cache()
        monkeypatch.undo()
        params.update_derived_parameters()
