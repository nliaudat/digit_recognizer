# multi_source_loader.py
import hashlib
import os
import zlib
import cv2
import time
import numpy as np
import tensorflow as tf
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor

import config as params
from utils.cache import (
    get_cached_in_memory, set_cached_in_memory, clear_cache,
    load_disk_cache, save_disk_cache, dataset_cache_path,
)
from utils.custom_logger import log_print
from utils.grouped_split import group_key, is_augmented, rows_from_source, split_indices

# One array per field, row for row with the images
RowMeta = namedtuple("RowMeta", "groups augmented names sources")

_meta = None         # RowMeta of the last loaded dataset
_last_split = None   # {split: (images, labels, names, sources, rows)} of the last get_data_splits()

class MultiSourceDataLoader:
    def __init__(self):
        self.all_images = []
        self.all_labels = []
        self.source_stats = {}
        self.all_groups = []
        self.all_augmented = []
        self.all_names = []
        self.all_sources = []
        self.last_names = None   # file names of the last _parallel_load, row for row
    
    def load_all_sources(self):
        """
        Load and combine all data sources
        """
        global _meta
        # Return cached data if available
        cached = get_cached_in_memory()
        if cached is not None and _meta is not None:
            print("📊 Using cached dataset...")
            return cached
        
        print("Loading multiple data sources...")
        print("=" * 50)
        
        for source_config in params.DATA_SOURCES:
            source_name = source_config['name']
            source_type = source_config['type']
            source_path = source_config['path']
            source_weight = source_config.get('weight', 1.0)
            
            log_print(f"Loading source: {source_name} (type: {source_type})", level=2)
            self.last_names = None
            
            if source_type == 'builtin':
                images, labels = self.load_builtin_dataset(source_name)
            elif source_type == 'folder_structure':
                images, labels = self.load_folder_structure(source_path)
            elif source_type == 'label_file':
                # Get optional labels file name, default to 'labels.txt'
                labels_file = source_config.get('labels', 'labels.txt')
                images, labels = self.load_label_file_dataset(source_path, labels_file)
            else:
                log_print(f"Unknown source type: {source_type}, skipping...", level=1)
                continue
            
            if len(images) == 0:
                log_print(f"  No data loaded from {source_name}, skipping...", level=1)
                continue
            
            # Which original each row comes from, so that the split can keep them together
            names = self.last_names
            if names is None:      # no file names (builtin set): every row is its own original
                names = [f"{source_name}-{i}" for i in range(len(images))]
            groups = np.array([group_key(n) for n in names])
            synthetic = source_config.get('is_synthetic', False)
            augmented = np.array([synthetic or is_augmented(n) for n in names], dtype=bool)
            names = np.array(names)

            # Apply sampling weight:
            #   weight < 1.0 → downsample (undersample)
            #   weight > 1.0 → upsample (repeat with replacement)
            #   weight = 1.0 → no change
            # The choice depends only on SHUFFLE_SEED and the source name, so it is the same
            # in every run and does not follow the training seed.
            rng = np.random.default_rng([params.SHUFFLE_SEED, zlib.crc32(source_name.encode())])
            if source_weight != 1.0 and len(images) > 0:
                sample_size = int(len(images) * source_weight)
                if sample_size < len(images):
                    # Downsample
                    indices = rng.choice(len(images), sample_size, replace=False)
                    images = images[indices]
                    labels = labels[indices]
                    groups, augmented, names = groups[indices], augmented[indices], names[indices]
                    log_print(f"  Downsampled to {sample_size} images (weight: {source_weight})", level=2)
                elif sample_size > len(images):
                    # Upsample with replacement
                    indices = rng.choice(len(images), sample_size, replace=True)
                    images = images[indices]
                    labels = labels[indices]
                    groups, augmented, names = groups[indices], augmented[indices], names[indices]
                    log_print(f"  Upsampled to {sample_size} images (weight: {source_weight})", level=2)
                else:
                    log_print(f"  Weight {source_weight} results in same count {sample_size}, no change", level=2)
            
            # Store source statistics
            self.source_stats[source_name] = {
                'count': len(images),
                'class_distribution': self.get_class_distribution(labels)
            }
            
            # Add to combined dataset
            self.all_images.append(images)
            self.all_labels.append(labels)
            self.all_groups.append(groups)
            self.all_augmented.append(augmented)
            self.all_names.append(names)
            self.all_sources.append(np.full(len(images), source_name))
            
            log_print(f"  Loaded {len(images)} images", level=2)
            log_print(f"  Class distribution: {self.source_stats[source_name]['class_distribution']}", level=2)
            log_print("-" * 30, level=2)
        
        if len(self.all_images) == 0:
            log_print("No data sources could be loaded.", level=1)
            images, labels = self.load_mnist_fallback()
            self.all_groups = [np.array([f"mnist-{i}" for i in range(len(images))])]
            self.all_names = self.all_groups
            self.all_sources = [np.full(len(images), "mnist")]
            self.all_augmented = [np.zeros(len(images), dtype=bool)]
        else:
            # Combine all sources
            images = np.concatenate(self.all_images, axis=0)
            labels = np.concatenate(self.all_labels, axis=0)
        
        # Cache the loaded data
        _meta = RowMeta(*(np.concatenate(rows) for rows in (
            self.all_groups, self.all_augmented, self.all_names, self.all_sources)))
        set_cached_in_memory(images, labels)
        log_print(f"\nCombined dataset:", level=2)
        log_print(f"  Total images: {len(images)}", level=2)
        log_print(f"  Sources: {list(self.source_stats.keys())}", level=2)
        return images, labels
    

    def load_builtin_dataset(self, dataset_name):
        """Load built-in datasets"""
        if dataset_name.lower() == 'mnist':
            (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
            
            # Combine train and test
            images = np.concatenate([x_train, x_test])
            labels = np.concatenate([y_train, y_test])
            
            # Convert to proper format
            if not params.USE_GRAYSCALE:
                images = np.stack([images] * 3, axis=-1)
            else:
                images = np.expand_dims(images, axis=-1)
            
            return images, labels
        else:
            print(f"Unknown builtin dataset: {dataset_name}")
            return np.array([]), np.array([])
    
    def _decode_image(self, image_path: str, label: int, target_h: int, target_w: int,
                      grayscale: bool):
        """Decode and resize a single image. Returns (image, label) or None on error."""
        flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
        img = cv2.imread(image_path, flag)
        if img is None or img.size == 0:
            return None
        img = cv2.resize(img, (target_w, target_h))
        if grayscale and img.ndim == 2:
            img = np.expand_dims(img, axis=-1)
        elif not grayscale and img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return img, label

    def _parallel_load(self, tasks: list, desc: str = "") -> tuple:
        """Run _decode_image in parallel. tasks = list of (path, label). Keeps their order."""
        h, w = params.INPUT_HEIGHT, params.INPUT_WIDTH
        grayscale = params.USE_GRAYSCALE
        n_workers = min(8, os.cpu_count() or 4)

        images, labels, names = [], [], []
        errors = 0
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(self._decode_image, p, lbl, h, w, grayscale) for p, lbl in tasks]
            done = 0
            total = len(futures)
            report_every = max(1, total // 10)
            for (path, _), f in zip(tasks, futures):
                result = f.result()
                done += 1
                if result is None:
                    errors += 1
                else:
                    images.append(result[0])
                    labels.append(result[1])
                    names.append(os.path.basename(path))
                if done % report_every == 0:
                    print(f"  {desc}: {done}/{total} loaded…", flush=True)
        if errors:
            print(f"  ⚠️  {errors} images could not be loaded and were skipped.")
        self.last_names = names
        return images, labels

    def load_folder_structure(self, dataset_path):
        """Load dataset from folder structure using parallel decoding."""
        if not os.path.exists(dataset_path):
            print(f"  Dataset path not found: {dataset_path}")
            return np.array([]), np.array([])

        tasks = []
        for class_label in range(params.NB_CLASSES):
            class_dir = os.path.join(dataset_path, str(class_label))
            if not os.path.exists(class_dir):
                continue
            for filename in os.listdir(class_dir):
                if any(filename.lower().endswith(ext) for ext in ('.jpg', '.jpeg', '.png', '.bmp')):
                    tasks.append((os.path.join(class_dir, filename), class_label))

        if not tasks:
            return np.array([]), np.array([])

        print(f"  📂 Loading {len(tasks)} images in parallel from {dataset_path}")
        images, labels = self._parallel_load(tasks, desc=os.path.basename(dataset_path))
        if not images:
            return np.array([]), np.array([])
        return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int32)
    
    def load_label_file_dataset(self, dataset_path, labels_file='labels.txt'):
        """Load dataset from a label file using parallel image decoding."""
        label_file_path = os.path.join(dataset_path, labels_file)
        images_dir = os.path.join(dataset_path, 'images')

        for path, desc in [
            (dataset_path, "Dataset path"),
            (label_file_path, "Label file"),
            (images_dir, "Images directory"),
        ]:
            if not os.path.exists(path):
                print(f"❌ {desc} does not exist: {path}")
                return np.array([]), np.array([])

        print(f"📁 Loading dataset from: {dataset_path}")
        print(f"📄 Using label file: {labels_file}")

        with open(label_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        if not lines:
            print("⚠️  Label file is empty")
            return np.array([]), np.array([])

        # Parse the label file first (fast, no I/O)
        tasks = []
        skipped = 0
        for line_num, raw in enumerate(lines, 1):
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t') if '\t' in line else line.split()
            if len(parts) < 2:
                skipped += 1
                continue
            filename, label_str = parts[0], parts[1]
            try:
                label = int(label_str)
            except ValueError:
                skipped += 1
                continue
            if label < 0 or label >= params.NB_CLASSES:
                skipped += 1
                continue
            image_path = os.path.join(images_dir, filename)
            if not os.path.exists(image_path):
                skipped += 1
                continue
            tasks.append((image_path, label))

        print(f"📄 {len(tasks)} valid entries found ({skipped} skipped in label file)")
        if not tasks:
            return np.array([]), np.array([])

        # Parallel decode
        t0 = time.time()
        images, labels = self._parallel_load(tasks, desc=os.path.basename(dataset_path))
        elapsed = time.time() - t0

        if not images:
            print("❌ No valid images were loaded")
            return np.array([]), np.array([])

        images_array = np.array(images, dtype=np.uint8)
        labels_array = np.array(labels, dtype=np.int32)
        print(f"✅ Loaded {len(images_array)} images in {elapsed:.1f}s "
              f"(shape: {images_array.shape})")
        return images_array, labels_array
    
    def load_mnist_fallback(self):
        """Fallback to MNIST if no sources work"""
        return self.load_builtin_dataset('mnist')
    
    def get_class_distribution(self, labels):
        """Get distribution of classes"""
        distribution = {}
        for i in range(params.NB_CLASSES):
            count = np.sum(labels == i)
            if count > 0:
                distribution[i] = count
        return distribution
    
    def print_detailed_stats(self):
        """Print detailed statistics about loaded data"""
        print("\n" + "=" * 50)
        print("DATA SOURCE STATISTICS")
        print("=" * 50)
        
        for source_name, stats in self.source_stats.items():
            print(f"\nSource: {source_name}")
            print(f"  Total images: {stats['count']}")
            print(f"  Class distribution:")
            for class_id, count in stats['class_distribution'].items():
                print(f"    Class {class_id}: {count} images")
        
        if len(self.all_images) > 0:
            combined_images = np.concatenate(self.all_images, axis=0)
            combined_labels = np.concatenate(self.all_labels, axis=0)
            
            print(f"\nCOMBINED DATASET:")
            print(f"  Total images: {len(combined_images)}")
            print(f"  Class distribution:")
            for i in range(params.NB_CLASSES):
                count = np.sum(combined_labels == i)
                percentage = (count / len(combined_labels)) * 100
                print(f"    Class {i}: {count} images ({percentage:.1f}%)")
    
def shuffle_dataset(images, labels, seed=params.SHUFFLE_SEED):
    """Shuffle images and labels together, without touching NumPy's global generator."""
    indices = np.random.RandomState(seed).permutation(len(images))
    return images[indices], labels[indices]

def _groups_path(cache_path):
    return cache_path[:-len(".npz")] + "_groups.npz"


def _shuffle_all(images, labels, meta):
    """shuffle_dataset for the images, the labels and their grouping, in one order."""
    order, _ = shuffle_dataset(np.arange(len(images)), np.arange(len(images)))
    return images[order], labels[order], RowMeta(*(rows[order] for rows in meta))


def load_combined_dataset():
    """Main function to load all data sources.

    Load order:
      1. In-memory cache  (same process, e.g. train_all.py loops)
      2. Disk NPZ cache   (cross-run, survives Docker restarts)
      3. Full parallel decode from source files
    """
    global _meta
    # 1. In-memory cache
    cached = get_cached_in_memory()
    if cached is not None and _meta is not None and len(_meta.groups) == len(cached[0]):
        print("📊 Using cached dataset...")
        return cached

    # 2. Disk cache (only with its grouping file; a cache without one is rebuilt)
    cache_path = dataset_cache_path(
        params.DATA_SOURCES, params.NB_CLASSES,
        params.INPUT_CHANNELS, params.INPUT_WIDTH, params.INPUT_HEIGHT,
        prefix="dataset",
    )
    groups_path = _groups_path(cache_path)
    cached = load_disk_cache(cache_path) if os.path.exists(groups_path) else None
    if cached is not None:
        with np.load(groups_path) as f:
            meta = RowMeta(*(f[k] for k in RowMeta._fields)) if set(RowMeta._fields) <= set(f.files) else None
        if meta is not None and len(meta.groups) == len(cached[0]):
            _meta = meta            # rows were shuffled before they were saved
            set_cached_in_memory(*cached)
            return cached

    # 3. Full load
    t0 = time.time()
    clear_cache()
    _meta = None
    loader = MultiSourceDataLoader()
    images, labels = loader.load_all_sources()
    loader.print_detailed_stats()
    print(f"⏱  Total source-load time: {time.time() - t0:.1f}s")

    images, labels, _meta = _shuffle_all(images, labels, _meta)
    save_disk_cache(cache_path, images, labels)
    np.savez_compressed(groups_path, **_meta._asdict())
    set_cached_in_memory(images, labels)
    return images, labels

def _load_whole_sources(source_names):
    """(images, labels, names, sources, augmented) of every file in these sources, unweighted."""
    parts = []
    for source in params.DATA_SOURCES:
        if source['name'] not in source_names:
            continue
        loader = MultiSourceDataLoader()
        if source['type'] == 'label_file':
            images, labels = loader.load_label_file_dataset(source['path'], source.get('labels', 'labels.txt'))
        elif source['type'] == 'folder_structure':
            images, labels = loader.load_folder_structure(source['path'])
        else:
            raise ValueError(f"Cannot exclude {source['name']}: its images have no file names")
        if len(images) == 0:
            raise ValueError(f"Cannot exclude {source['name']}: no image could be read from {source['path']}")
        names = np.array(loader.last_names)
        augmented = [source.get('is_synthetic', False) or is_augmented(name) for name in names]
        parts.append((images, labels, names, np.full(len(images), source['name']), np.array(augmented, dtype=bool)))
    return [np.concatenate(field) for field in zip(*parts)]


def get_data_splits():
    """
    Get train/validation/test splits from combined data sources.

    Rows from one original stay on one side; see utils/grouped_split.py.

    Sources named in params.EXCLUDE_SOURCES are left out of all three, with every copy of
    their images in other folders. Mixup images are left out too, because their file name
    gives only one of the two parents. get_last_split("unseen") returns the originals of
    the excluded sources. The rest of the split does not move.

    Sources with 'train_only' (labels that are not certain) are never used for validation
    or test. Like an augmented copy, such an image is dropped when its original is held out.
    """
    global _last_split
    excluded = list(getattr(params, 'EXCLUDE_SOURCES', []))
    unknown = set(excluded) - {s['name'] for s in params.DATA_SOURCES}
    if unknown:
        raise ValueError(f"Unknown source(s) to exclude: {sorted(unknown)}. "
                         f"Known: {[s['name'] for s in params.DATA_SOURCES]}")
    # Load and combine all data sources
    images, labels = load_combined_dataset()
    groups, augmented, names, sources = _meta

    # Use specified percentage of data (already shuffled)
    n = int(len(images) * params.TRAINING_PERCENTAGE)
    print(f"\nUsing {n} samples ({params.TRAINING_PERCENTAGE*100}% of available)")

    train_only = [s['name'] for s in params.DATA_SOURCES if s.get('train_only')]
    train, val, test = split_indices(
        images[:n], groups[:n], augmented[:n] | np.isin(sources[:n], train_only),
        val_fraction=params.VALIDATION_SPLIT, seed=params.SHUFFLE_SEED,
    )
    splits = {"train": train, "val": val, "test": test, "test_all_sources": test}
    if excluded:
        # All files of these sources, not only those the weights picked: a file that was
        # not picked can still have copies in other folders.
        whole = _load_whole_sources(excluded)
        dropped, unseen = rows_from_source(
            np.concatenate([images[:n], whole[0]]),
            np.concatenate([groups[:n], [group_key(name) for name in whole[2]]]),
            np.concatenate([augmented[:n], whole[4]]),
            np.arange(n + len(whole[0])) >= n)
        dropped, unseen = dropped[:n], unseen - n
        dropped |= np.char.find(names[:n], "_mixup_") >= 0
        for side in ("train", "val", "test"):
            splits[side] = splits[side][~dropped[splits[side]]]
        print(f"\n🚫 Excluded sources: {', '.join(excluded)} ({len(unseen)} originals kept as unseen data)")
        train, val, test = splits["train"], splits["val"], splits["test"]
    _last_split = {k: (images, labels, names, sources, rows) for k, rows in splits.items()}
    if excluded:
        _last_split["unseen"] = (*whole[:4], unseen)
    x_train, y_train = images[train], labels[train]
    x_val, y_val = images[val], labels[val]
    x_test, y_test = images[test], labels[test]

    print(f"\nFinal Data Splits (grouped by original; validation and test hold originals only):")
    print(f"  Training: {len(x_train)} samples")
    print(f"  Validation: {len(x_val)} samples")
    print(f"  Test: {len(x_test)} samples")
    print(f"  Dropped (copies of held-out images, excluded sources): {n - len(train) - len(val) - len(test)}")

    # Print final class distribution
    print(f"\nFinal Class Distribution:")
    for split_name, x, y in [("Training", x_train, y_train), 
                            ("Validation", x_val, y_val), 
                            ("Test", x_test, y_test)]:
        print(f"  {split_name}:")
        for i in range(params.NB_CLASSES):
            count = np.sum(y == i)
            if count > 0:
                percentage = (count / len(y)) * 100
                print(f"    Class {i}: {count} ({percentage:.1f}%)")
    
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)

def get_last_split(split):
    """(images, labels, names, sources) of one side of the last get_data_splits(), or None.

    split: train, val, test, unseen (only with EXCLUDE_SOURCES), or test_all_sources
    (the test set before any source was excluded).
    """
    if not _last_split or split not in _last_split:
        return None
    images, labels, names, sources, rows = _last_split[split]
    return images[rows], labels[rows], names[rows], sources[rows]


def split_hash(split):
    """Digest of the names, labels and pixels of one side. Does not depend on row order."""
    images, labels, names, sources = get_last_split(split)
    rows = sorted(f"{s}/{n}:{int(y)}:{hashlib.md5(x.tobytes()).hexdigest()}"
                  for x, y, n, s in zip(images, labels, names, sources))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:16]


# clear_cache is imported from utils.cache — kept here for backward compatibility
