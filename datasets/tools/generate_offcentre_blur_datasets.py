"""
Generate two static augmentation sets for meters that the model has never seen:

    datasets/static_augmentation_off-centre   digits moved sideways, partly cut off
    datasets/static_augmentation_blur         out of focus, or moved during the exposure

    python datasets/tools/generate_offcentre_blur_datasets.py
    python datasets/tools/generate_offcentre_blur_datasets.py --only blur --per-source 100 --output-root temp

Labels come from the label files of the originals, not from the file names. The value of a
rolling digit is its height in the window, so images are moved sideways and hardly up or down.
A copy is named <original>_000_aug_offc.jpg or <original>_000_aug_blur.jpg: the training
split recognises its original by that and drops the copies of validation and test images.
The same seed gives the same images.
"""
import argparse
import os
import shutil
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

DATASETS = Path(__file__).resolve().parent.parent
SOURCES = ("Tenth-of-step-of-a-meter-digit", "real_integra", "real_integra_bad_predictions",
           "GWF_watermeter", "dryad_wordwheel", "scut_wmn", "ufpr_amr")
WIDTH, HEIGHT = 20, 32            # input of the models
SHIFT_X = (0.08, 0.20)            # part of the width, to either side (10 % is only 2 pixels)
SHIFT_Y = 0.03                    # part of the height, up or down
FOCUS_SIGMA = (0.6, 1.3)          # pixels of the 20x32 image
MOTION_LENGTH = (2.0, 4.0)        # pixels of the 20x32 image


def off_centre(image, rng):
    h, w = image.shape[:2]
    dx = rng.uniform(*SHIFT_X) * w * rng.choice((-1, 1))
    dy = rng.uniform(-SHIFT_Y, SHIFT_Y) * h
    moved = cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(moved, (WIDTH, HEIGHT))


def blur(image, rng):
    """Blur at a larger size, so that a movement can be shorter than a pixel of the result."""
    scale = 4
    large = cv2.resize(image, (WIDTH * scale, HEIGHT * scale))
    if rng.random() < 0.5:
        large = cv2.GaussianBlur(large, (0, 0), rng.uniform(*FOCUS_SIGMA) * scale)
    else:
        half, angle = rng.uniform(*MOTION_LENGTH) * scale / 2, rng.uniform(0, np.pi)
        size = 2 * int(np.ceil(half)) + 1
        kernel, centre = np.zeros((size, size), np.float32), size // 2
        for t in np.linspace(-half, half, 4 * size):
            kernel[int(round(centre + t * np.sin(angle))), int(round(centre + t * np.cos(angle)))] = 1
        large = cv2.filter2D(large, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(large, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


KINDS = {"off-centre": ("offc", off_centre), "blur": ("blur", blur)}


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


def generate(kind, datasets=DATASETS, output_root=DATASETS, sources=SOURCES, per_source=2500, seed=42):
    """Write one set, in place of an earlier version of it. Returns the number of images."""
    tag, transform = KINDS[kind]
    target = Path(output_root) / f"static_augmentation_{kind}"
    building = target.with_name(target.name + "_building")
    if building.exists():
        shutil.rmtree(building)
    (building / "images").mkdir(parents=True)

    rows = {10: [], 100: []}
    for source in sources:
        folder = Path(datasets) / source
        labels = {classes: read_labels(folder / f"labels_{classes}.txt") for classes in rows}
        names = sorted(labels[10])
        rng = np.random.default_rng([seed, zlib.crc32(f"{kind}/{source}".encode())])
        if len(names) > per_source:
            names = [names[i] for i in sorted(rng.choice(len(names), per_source, replace=False))]
        written = 0
        for name in names:
            image = cv2.imread(str(folder / "images" / name))
            if image is None:
                print(f"⚠️  {source}: cannot read {name}, skipped")
                continue
            new_name = f"{name.rsplit('.', 1)[0]}_000_aug_{tag}.jpg"
            path = building / "images" / new_name
            if path.exists():
                raise ValueError(f"{source}: {new_name} was already made from another source")
            ok = cv2.imwrite(str(path), transform(image, rng), [
                cv2.IMWRITE_JPEG_QUALITY, 95, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
            if not ok:
                raise OSError(f"cannot write {path}")
            for classes in rows:
                if name in labels[classes]:       # some originals have no 100-class label
                    rows[classes].append((new_name, labels[classes][name]))
            written += 1
        print(f"   {source}: {written} images")

    for classes in rows:
        write_labels(building, classes, rows[classes], seed)
    if target.exists():                           # only now is the new set complete
        shutil.rmtree(target)
    os.replace(building, target)
    print(f"✅ {target}: {len(rows[10])} images, {len(rows[100])} with a 100-class label")
    return len(rows[10])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=KINDS, help="Generate one of the two sets.")
    parser.add_argument("--per-source", type=int, default=2500, help="Most images to take from one source (default: 2500).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=DATASETS, help="Folder for the new sets (default: datasets/).")
    args = parser.parse_args()
    for kind in [args.only] if args.only else KINDS:
        print(f"🛠️  static_augmentation_{kind}")
        generate(kind, output_root=args.output_root, per_source=args.per_source, seed=args.seed)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
