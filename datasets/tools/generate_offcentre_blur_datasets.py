"""
Generate two static augmentation sets for meters that the model has never seen:

    datasets/static_augmentation_off-centre   digits moved sideways, partly cut off
    datasets/static_augmentation_blur         out of focus, or moved during the exposure

    python datasets/tools/generate_offcentre_blur_datasets.py
    python datasets/tools/generate_offcentre_blur_datasets.py --only blur --total 700 --output-root temp

The sources and their shares are those of generate_augmented_dataset.py: each real dataset
gets images in proportion to its weight in config/data_sources.py. The value of a
rolling digit is its height in the window, so images are moved sideways and hardly up or down.
A copy is named <original>_000_aug_offc.jpg or <original>_000_aug_blur.jpg: the training
split recognises its original by that and drops the copies of validation and test images.
The same seed gives the same images.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_augmented_dataset import DATASETS, build, read_labels  # noqa: E402

TOTAL = 14500                     # images per set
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


def generate(kind, datasets=DATASETS, output_root=DATASETS, weights=None, total=TOTAL, seed=42):
    """Write one set, in place of an earlier version of it. Returns {classes: {source: images}}."""
    tag, transform = KINDS[kind]

    def start(source, names, labels, rng):
        return lambda name, image, made: (f"{{stem}}_{{number:03d}}_aug_{tag}.jpg", transform(image, rng))

    return build(Path(output_root) / f"static_augmentation_{kind}", kind, start,
                 datasets, weights, total, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=KINDS, help="Generate one of the two sets.")
    parser.add_argument("--total", type=int, default=TOTAL, help=f"Images per set (default: {TOTAL}).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=DATASETS, help="Folder for the new sets (default: datasets/).")
    args = parser.parse_args()
    for kind in [args.only] if args.only else KINDS:
        print(f"🛠️  static_augmentation_{kind}")
        generate(kind, output_root=args.output_root, total=args.total, seed=args.seed)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
