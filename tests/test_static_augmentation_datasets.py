"""The static sets take every real source, by weight, with the labels of the originals."""
import importlib.util
import os

import cv2
import numpy as np
import pytest

from utils.grouped_split import group_key, is_augmented

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "static_sets", os.path.join(ROOT, "datasets", "tools", "generate_augmented_dataset.py"))
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)

WEIGHTS = {10: {"heavy": 3.0, "light": 1.0}, 100: {"heavy": 1.0, "light": 1.0}}


def test_sources_are_the_real_datasets_without_failed_predictions():
    weights = tool.source_weights()
    for classes in tool.CLASSES:
        assert {"dryad_wordwheel", "scut_wmn", "ufpr_amr", "GWF_watermeter"} <= set(weights[classes])
        assert not any(n.startswith(("failed_predictions", "static_augmentation")) for n in weights[classes])


@pytest.fixture
def originals(tmp_path):
    truth = {}
    for source in ("heavy", "light"):
        (tmp_path / source / "images").mkdir(parents=True)
        names = [f"{i % 10}.0_{source}{i}x.png" for i in range(100)]
        for i, name in enumerate(names):
            pixels = np.random.default_rng(i).integers(0, 255, (32, 20, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_path / source / "images" / name), pixels)
        # labels that the file names do not show
        truth[source] = {n: (i + 3) % 10 for i, n in enumerate(names)}
        for classes, factor in ((10, 1), (100, 10)):
            (tmp_path / source / f"labels_{classes}.txt").write_text(
                "".join(f"{n}\t{y * factor}\n" for n, y in truth[source].items()))
    return tmp_path, truth


@pytest.mark.parametrize("kind", tool.TOTALS)
def test_shares_labels_and_names(originals, kind):
    root, truth = originals
    out = root / "out"
    counts = tool.generate(kind, datasets=root, output_root=out, weights=WEIGHTS, total=400)
    assert counts == {10: {"heavy": 300, "light": 100}, 100: {"heavy": 200, "light": 200}}

    folder = out / tool.FOLDERS[kind]
    for classes, factor in ((10, 1), (100, 10)):
        labels = tool.read_labels(folder / f"labels_{classes}.txt")
        assert len(labels) == 400
        for name, label in labels.items():
            assert is_augmented(name) and (folder / "images" / name).is_file()
            source = "heavy" if "heavy" in name else "light"
            parent = next(n for n in truth[source] if group_key(n) == group_key(name))
            assert label == truth[source][parent] * factor


@pytest.mark.parametrize("kind", tool.TOTALS)
def test_originals_that_differ_only_in_extension(originals, kind):
    root, _ = originals
    images = root / "light" / "images"
    cv2.imwrite(str(images / "3.0_light0x.bmp"), cv2.imread(str(images / "0.0_light0x.png")))
    cv2.imwrite(str(images / "0.0_light0x.bmp"), cv2.imread(str(images / "1.0_light1x.png")))
    for classes, label in ((10, 3), (100, 30)):
        with open(root / "light" / f"labels_{classes}.txt", "a") as f:
            f.write(f"0.0_light0x.bmp\t{label}\n")
    counts = tool.generate(kind, datasets=root, output_root=root / "out", weights=WEIGHTS, total=400)
    assert len(os.listdir(root / "out" / tool.FOLDERS[kind] / "images")) >= max(sum(c.values()) for c in counts.values())


def test_missing_source_stops_the_run(originals):
    root, _ = originals
    weights = {c: {**w, "absent": 1.0} for c, w in WEIGHTS.items()}
    with pytest.raises(FileNotFoundError, match="absent"):
        tool.generate("static", datasets=root, output_root=root / "out", weights=weights, total=10)


def test_same_seed_same_images(originals):
    root, _ = originals
    for out in ("a", "b"):
        tool.generate("static", datasets=root, output_root=root / out, weights=WEIGHTS, total=40)
    a, b = (root / x / "static_augmentation" / "images" for x in "ab")
    assert sorted(os.listdir(a)) == sorted(os.listdir(b))
    assert all((a / n).read_bytes() == (b / n).read_bytes() for n in os.listdir(a))


def test_source_for_10_classes_only(originals):
    root, _ = originals
    (root / "light" / "labels_100.txt").unlink()
    weights = {10: WEIGHTS[10], 100: {"heavy": 1.0}}
    counts = tool.generate("static", datasets=root, output_root=root / "out", weights=weights, total=200)
    assert counts == {10: {"heavy": 150, "light": 50}, 100: {"heavy": 200, "light": 0}}
