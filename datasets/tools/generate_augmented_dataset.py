"""
Generate the two static augmentation sets from every real dataset:

    datasets/static_augmentation         augmented copies, about half of them polarity-inverted
    datasets/static_augmentation_mixup   blends of two images with almost the same reading

    python datasets/tools/generate_augmented_dataset.py
    python datasets/tools/generate_augmented_dataset.py --only static --total 5000 --output-root temp

The sources are the real datasets of config/data_sources.py, without the failed predictions.
Each one gets a share of the images equal to its share of the weighted images
(labelled images x weight), separately for the 10-class and the 100-class label file.
Labels come from the label files of the originals, not from the file names.
A copy is named <original>_000_aug.jpg or <original>_mixup_000.jpg: the training split
recognises its original by that and drops the copies of validation and test images.
The same seed gives the same images.
"""
import argparse
import os
import random
import runpy
import shutil
import sys
import zlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parent
DATASETS = TOOLS.parent
ROOT = DATASETS.parent
CLASSES = (10, 100)
TOTALS = {"static": 72000, "mixup": 11300}
FOLDERS = {"static": "static_augmentation", "mixup": "static_augmentation_mixup"}
MIXUP_ALPHA = 0.2
DEFAULT_PARAMS = "augmentation_params_real_integra.json"   # for a source without its own file


def source_weights():
    """{classes: {source: weight}} of the real datasets, read from config/data_sources.py."""
    weights = {}
    saved_env, saved_config = os.environ.get("DIGIT_NB_CLASSES"), sys.modules.pop("config", None)
    try:
        for classes in CLASSES:
            os.environ["DIGIT_NB_CLASSES"] = str(classes)
            sources = runpy.run_path(str(ROOT / "config" / "data_sources.py"))["DATA_SOURCES"]
            weights[classes] = {Path(s["path"]).name: s["weight"] for s in sources
                                if not s.get("is_synthetic") and not s["name"].startswith("failed_predictions")}
    finally:
        if saved_config is not None:
            sys.modules["config"] = saved_config
        if saved_env is None:
            os.environ.pop("DIGIT_NB_CLASSES", None)
        else:
            os.environ["DIGIT_NB_CLASSES"] = saved_env
    return weights


def read_labels(path):
    if not path.is_file():
        return {}
    rows = (line.split("\t") for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {name: int(label) for name, label in rows}


def write_labels(folder, classes, rows, seed):
    """labels_<classes>.txt in name order, and the same lines shuffled."""
    lines = [f"{name}\t{label}\n" for name, label in sorted(rows)]
    shuffled = [lines[i] for i in np.random.default_rng([seed, classes]).permutation(len(lines))]
    for suffix, content in (("", lines), ("_shuffle", shuffled)):
        with open(folder / f"labels_{classes}{suffix}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(content)


def quotas(labels, weights, total):
    """{classes: {source: number of images}}, proportional to labelled images x weight."""
    result = {}
    for classes in CLASSES:
        # a source of one class count only gets no images for the other
        effective = {s: len(labels[s][classes]) * weights[classes].get(s, 0) for s in labels}
        whole = sum(effective.values())
        result[classes] = {s: round(total * e / whole) if whole else 0 for s, e in effective.items()}
    return result


class Augmenter:
    """The augmentations of static_augmentation.py, on one image at a time."""

    def __init__(self):
        sys.path.insert(0, str(TOOLS))
        import static_augmentation
        self.module = static_augmentation

    def use(self, source):
        """Take the settings of augmentation_params_<source>.json."""
        path = TOOLS / f"augmentation_params_{source}.json"
        engine = object.__new__(self.module.SingleShotAugmentor)    # its __init__ works on whole folders
        engine.config = self.module.AugmentationConfig(str(path if path.is_file() else TOOLS / DEFAULT_PARAMS))
        engine.input_shape, engine.use_grayscale = self.module.INPUT_SHAPE, self.module.USE_GRAYSCALE
        # inversion is done here, on exactly half of the copies
        engine.selected_augmentations = [a for a in engine.config.get_enabled_augmentations()
                                         if a != "polarity_inversion"]
        self.module.SAVE_AUGMENTED_IMAGES = False
        self.engine = engine

    def __call__(self, image, invert):
        base = self.engine.ensure_correct_shape(image.astype(np.float32) / 255.0)
        for _ in range(100):                                        # no plain copy of the original
            result = self.engine.augment_single_image(base, None, None, 0)
            if not np.array_equal((result * 255).astype(np.uint8), (base * 255).astype(np.uint8)):
                break
        if invert:
            result = self.engine.apply_polarity_inversion(result)
        return (np.clip(result, 0, 1) * 255).astype(np.uint8)


def partner_finder(names, labels):
    """For mixup: images of the same source whose reading is at most one tenth away."""
    by_tenth, by_digit = {}, {}
    for name in names:
        if name in labels[100]:
            by_tenth.setdefault(labels[100][name], []).append(name)
        if name in labels[10]:
            by_digit.setdefault(labels[10][name], []).append(name)

    def find(name):
        if name in labels[100]:
            tenth = labels[100][name]
            found = [n for d in (-1, 0, 1) for n in by_tenth.get((tenth + d) % 100, [])]
        else:
            found = by_digit.get(labels[10].get(name), [])
        return [n for n in found if n != name]

    return find


def write_image(path, image):
    if path.exists():
        raise ValueError(f"{path.name} was already made from another image")
    ok = cv2.imwrite(str(path), image, [
        cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
    if not ok:
        raise OSError(f"cannot write {path}")


def build(target, kind, start_source, datasets=DATASETS, weights=None, total=0, seed=42):
    """Write one set, in place of an earlier version of it. Returns {classes: {source: images}}.

    start_source(source, names, labels, rng) returns make(name, image, made), which gives
    (pattern of the file name, new image) or None if it can make nothing from this image.
    """
    weights = weights or source_weights()
    datasets = Path(datasets)
    labels = {s: {c: read_labels(datasets / s / f"labels_{c}.txt") for c in CLASSES} for s in weights[10]}
    missing = [s for s in weights[10] if not labels[s][10]]
    if missing:                       # a silently absent source is what this script must not do
        raise FileNotFoundError(f"No 10-class labels in {datasets} for: {', '.join(missing)}")
    quota = quotas(labels, weights, total)

    target = Path(target)
    building = target.with_name(target.name + "_building")
    if building.exists():
        shutil.rmtree(building)
    (building / "images").mkdir(parents=True)

    rows = {c: [] for c in CLASSES}
    counts = {c: {} for c in CLASSES}
    for source in weights[10]:
        source_seed = [seed, zlib.crc32(f"{kind}/{source}".encode())]
        rng = np.random.default_rng(source_seed)
        random.seed(f"{source_seed}")                  # the augmentations use the global generators
        np.random.seed(source_seed)
        names = sorted(set(labels[source][10]) | set(labels[source][100]))
        make = start_source(source, names, labels[source], rng)
        need = {c: quota[c][source] for c in CLASSES}
        made, numbered = 0, Counter()                  # a.jpg and a.png must not get one name
        while any(need.values()):                      # every original once before any a second time
            before = made
            for index in rng.permutation(len(names)):
                name = names[index]
                wanted = [c for c in CLASSES if need[c] and name in labels[source][c]]
                if not wanted:
                    continue
                image = cv2.imread(str(datasets / source / "images" / name))
                if image is None:
                    print(f"⚠️  {source}: cannot read {name}, skipped")
                    continue
                new = make(name, image, made)
                if new is None:
                    continue
                pattern, result = new
                stem = name.rsplit(".", 1)[0]
                new_name = pattern.format(stem=stem, number=numbered[stem])
                write_image(building / "images" / new_name, result)
                made += 1
                numbered[stem] += 1
                for c in wanted:
                    rows[c].append((new_name, labels[source][c][name]))
                    need[c] -= 1
            if made == before:
                break
        for c in CLASSES:
            counts[c][source] = quota[c][source] - need[c]
        print(f"   {source:32s} {made:6d} images   (10 classes: {counts[10][source]}, "
              f"100 classes: {counts[100][source]})", flush=True)

    for c in CLASSES:
        write_labels(building, c, rows[c], seed)
    if target.exists():                                # only now is the new set complete
        shutil.rmtree(target)
    os.replace(building, target)
    print(f"✅ {target}: {len(rows[10])} with a 10-class label, {len(rows[100])} with a 100-class label")
    return counts


def generate(kind, datasets=DATASETS, output_root=DATASETS, weights=None, total=None, seed=42):
    """Write static_augmentation or static_augmentation_mixup."""
    augment = Augmenter() if kind == "static" else None

    def augmented(source, names, labels, rng):
        augment.use(source)
        return lambda name, image, made: ("{stem}_{number:03d}_aug.jpg", augment(image, invert=made % 2 == 1))

    def mixed(source, names, labels, rng):
        partners = partner_finder(names, labels)

        def make(name, image, made):
            others = partners(name)
            if not others:
                return None
            other = cv2.imread(str(Path(datasets) / source / "images" / others[rng.integers(len(others))]))
            if other is None:
                return None
            share = rng.beta(MIXUP_ALPHA, MIXUP_ALPHA)
            share = max(share, 1 - share)              # the label is that of the stronger image
            return "{stem}_mixup_{number:03d}.jpg", cv2.addWeighted(
                cv2.resize(image, (20, 32)), share, cv2.resize(other, (20, 32)), 1 - share, 0)

        return make

    return build(Path(output_root) / FOLDERS[kind], kind, augmented if augment else mixed,
                 datasets, weights, TOTALS[kind] if total is None else total, seed)


def main(kinds=tuple(TOTALS)):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=TOTALS, help="Generate one of the two sets.")
    parser.add_argument("--total", type=int, help=f"Images per set (default: {TOTALS}).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=DATASETS, help="Folder for the new sets (default: datasets/).")
    args = parser.parse_args()
    for kind in [args.only] if args.only else kinds:
        print(f"🛠️  {FOLDERS[kind]}")
        generate(kind, output_root=args.output_root, total=args.total, seed=args.seed)


if __name__ == "__main__":
    main()
