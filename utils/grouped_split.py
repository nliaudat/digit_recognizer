"""Train / validation / test split that keeps each original image on one side.

The loader repeats images (source weights) and several folders hold augmented copies, so a
split over rows puts the same picture on both sides. Here rows are grouped by original:

* repeats, augmented copies and pixel-identical files share a group;
* validation and test get real originals only, each one once;
* training gets everything else in the training groups, repeats and augmented copies included;
* augmented copies of a validation or test original are dropped.

A group's side depends only on a hash of its name, so it does not move when the data is
reshuffled, reweighted or extended.

Known gap: a mixup file names only its first parent. Its second parent may be a held-out image.
"""
import hashlib
import re

import numpy as np

_AUGMENTED = re.compile(r"_\d{3}_aug|_aug_|_mixup_")
_WINDOW = re.compile(r"(dryad\d_train\d+|scut_\d+|ufpr_(?:train|valid)-[\d_]+?|pub\d+(?=_p\d+))(?:_p\d+)?_w\d")
_TIME = re.compile(r"\d{8}-\d{6}|(?<![\d.])1[5-9]\d{8}(?!\d)")


def is_augmented(filename: str) -> bool:
    return bool(_AUGMENTED.search(filename))


def group_key(filename: str) -> str:
    """Name of the original that a file comes from."""
    window = _WINDOW.search(filename)
    if window:                              # wheels cut from one window stay together
        return window.group(1)
    stem = filename.rsplit(".", 1)[0] if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")) else filename
    cut = _AUGMENTED.search(stem)
    if cut:
        stem = stem[:cut.start()]
    stamp = _TIME.search(stem)
    if stamp:                               # capture time: survives relabelled and renamed copies
        return stamp.group(0)
    return re.sub(r"^(\d(\.\d+)?_)+", "", stem)   # leading labels differ between copies


def _merge_identical(images, groups):
    """Give one name to groups that share a pixel-identical image."""
    parent = {}

    def find(g):
        while parent.setdefault(g, g) != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    first = {}
    hashes = [hashlib.md5(img.tobytes()).digest() for img in images]
    for h, g in zip(hashes, groups):
        a, b = find(first.setdefault(h, g)), find(g)
        if a != b:
            parent[max(a, b)] = min(a, b)
    return [find(g) for g in groups], hashes


def rows_from_source(images, groups, augmented, from_source):
    """Return (mask, originals) for the rows marked in from_source.

    mask: every row that shows one of their images, copies in other folders included.
    originals: the marked real images, each one once.
    """
    merged, hashes = _merge_identical(images, [str(g) for g in groups])
    marked = {g for g, m in zip(merged, from_source) if m}
    mask = np.array([g in marked for g in merged], dtype=bool)
    originals, seen = [], set()
    for i, (h, a, m) in enumerate(zip(hashes, augmented, from_source)):
        if m and not a and h not in seen:
            seen.add(h)
            originals.append(i)
    return mask, np.array(originals, dtype=np.int64)


def split_indices(images, groups, augmented, val_fraction, test_fraction=0.2, seed=0):
    """Return (train, val, test) row indices. val_fraction is taken from what is not test."""
    merged, hashes = _merge_identical(images, [str(g) for g in groups])
    with_original = {g for g, a in zip(merged, augmented) if not a}

    def side(g):
        if g not in with_original:          # nothing real to evaluate on
            return 0
        u = int.from_bytes(hashlib.md5(f"{seed}:{g}".encode()).digest()[:8], "big") / 2 ** 64
        if u < test_fraction:
            return 2
        return 1 if u < test_fraction + (1 - test_fraction) * val_fraction else 0

    out = ([], [], [])
    seen = set()
    sides = {}
    for i, (g, a) in enumerate(zip(merged, augmented)):
        s = sides[g] if g in sides else sides.setdefault(g, side(g))
        if s:
            if a or hashes[i] in seen:
                continue
            seen.add(hashes[i])
        out[s].append(i)
    return tuple(np.array(v, dtype=np.int64) for v in out)
