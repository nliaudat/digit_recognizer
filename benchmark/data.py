"""
benchmark/data.py
=================
Test data loading and model discovery for benchmarking.

Extracted from bench_predict.py.
"""

import hashlib
import importlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from tqdm import tqdm

import config as params
from utils.cache import load_disk_cache, save_disk_cache, dataset_cache_path, source_content_signature
from utils.multi_source_loader import clear_cache
from utils.preprocess import preprocess_for_inference
from .predictor import get_model_metadata, is_valid_tflite_model

logger = logging.getLogger(__name__)

# In-memory cache for test data
_cached_test_data = None
_cached_test_data_params = None


# ── TFLite Model Pairing Helper ────────────────────────────────────────────

def _get_paired_tflite_files(dir_path):
    """Find float32 + uint8 TFLite file pairs in a directory.

    Returns a dict with keys 'uint8' and 'float32' (each may be None if
    that variant is not found). Also adds 'all' for backward-compat listing.

    Recognised patterns:
      - uint8:   *_integer_quant_uint8.tflite
      - float32: *_float32.tflite  or  *_integer_quant_float32.tflite
      - legacy:  *_full_integer_quant.tflite  (treated as float32 if no better match)
    """
    all_tflite = [f for f in os.listdir(dir_path)
                  if f.endswith('.tflite') and not f.endswith('_float.tflite')]

    result = {'uint8': None, 'float32': None, 'all': sorted(all_tflite)}

    # uint8 variant
    uint8_candidates = [f for f in all_tflite if f.endswith('_integer_quant_uint8.tflite')]
    if uint8_candidates:
        result['uint8'] = uint8_candidates[0]

    # float32 variant (prefer canonical *_float32.tflite, fall back to legacy patterns)
    float32_candidates = (
        [f for f in all_tflite if f.endswith('_float32.tflite') and not f.endswith('_quantized_float32.tflite')] +
        [f for f in all_tflite if f.endswith('_integer_quant_float32.tflite')] +
        [f for f in all_tflite if f.endswith('_full_integer_quant.tflite')] +
        [f for f in all_tflite if f.endswith('_quantized_float32.tflite')]  # chip-specific fallback
    )
    # Deduplicate while preserving order
    seen = set()
    float32_unique = []
    for f in float32_candidates:
        if f not in seen:
            seen.add(f)
            float32_unique.append(f)
    if float32_unique:
        result['float32'] = float32_unique[0]

    return result


# ── Model Path Finding ────────────────────────────────────────────────────

def load_image_from_path(image_path, input_channels):
    """Load image from specified path based on model's input requirements.

    Colour images stay in OpenCV's BGR order: the models are trained on it.
    """
    if not os.path.exists(image_path):
        return None

    if input_channels == 1:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    else:
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    return image


def find_model_path(model_name=None, input_dir=None):
    """Find the model path based on model name"""
    if input_dir is None:
        input_dir = params.OUTPUT_DIR

    all_dirs = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]

    # Filter out non-training directories
    training_dirs = []
    for dir_name in all_dirs:
        dir_path = os.path.join(input_dir, dir_name)
        paired = _get_paired_tflite_files(dir_path)
        if (paired['uint8'] is not None or paired['float32'] is not None) and not dir_name.startswith('test_results'):
            training_dirs.append(dir_name)

    if not training_dirs:
        logger.error(f"No training directories with TFLite models found in {input_dir}.")
        return None

    if model_name:
        model_name_clean = model_name.replace('.tflite', '')

        # First, check if model_name matches a training directory
        matching_dirs = [d for d in training_dirs if model_name_clean in d]
        if matching_dirs:
            best_match = None
            for dir_name in matching_dirs:
                if dir_name == model_name_clean:
                    best_match = dir_name
                    break
            if not best_match and matching_dirs:
                best_match = matching_dirs[0]

            training_path = os.path.join(input_dir, best_match)
            paired = _get_paired_tflite_files(training_path)
            # Return the uint8 path (preferred for ESP32), but also carry float32 info
            if paired['uint8']:
                return os.path.join(training_path, paired['uint8'])
            if paired['float32']:
                return os.path.join(training_path, paired['float32'])

        # If no directory match, search for specific model files
        for training_dir in sorted(training_dirs, reverse=True):
            training_path = os.path.join(input_dir, training_dir)
            paired = _get_paired_tflite_files(training_path)
            for variant_key in ('uint8', 'float32'):
                model_file = paired[variant_key]
                if model_file is None:
                    continue
                model_file_clean = model_file.replace('.tflite', '')
                if (model_name_clean == model_file_clean or
                    model_name_clean in model_file_clean or
                    model_name == model_file):
                    return os.path.join(training_path, model_file)

        logger.warning(f"Model or directory '{model_name}' not found in any training directory.")
        return None

    else:
        # Default: latest training directory
        latest_training = sorted(training_dirs)[-1]
        latest_dir_path = os.path.join(input_dir, latest_training)
        paired = _get_paired_tflite_files(latest_dir_path)
        if paired['uint8']:
            return os.path.join(latest_dir_path, paired['uint8'])
        if paired['float32']:
            return os.path.join(latest_dir_path, paired['float32'])

        logger.error(f"No TFLite model found in: {latest_dir_path}")
        return None


# ── Model Discovery ───────────────────────────────────────────────────────

def get_all_models(quantized_only=False, subfolder=None, input_dir=None,
                   exclude_model=None, debug=False, model_list=None,
                   iot_compat=True):
    """Get all available models with parameters count - with error handling.
    
    Args:
        quantized_only: If True, only return quantized models
        subfolder: If specified, only look in this specific subfolder
        exclude_model: List of model names or strings to exclude from testing
        debug: Enable debug output
        model_list: Optional list of specific models to include (names or directories)
        iot_compat: If True, exclude models with 'float32' or 'dynamic_range' in name
    """
    if input_dir is None:
        input_dir = params.OUTPUT_DIR

    all_dirs = [d for d in os.listdir(input_dir) if os.path.isdir(os.path.join(input_dir, d))]

    # Filter out non-training directories
    training_dirs = []
    for dir_name in all_dirs:
        dir_path = os.path.join(input_dir, dir_name)
        paired = _get_paired_tflite_files(dir_path)
        if (paired['uint8'] is not None or paired['float32'] is not None) and not dir_name.startswith('test_results'):
            training_dirs.append(dir_name)

    # Filter by subfolder if specified
    if subfolder:
        if subfolder in training_dirs:
            training_dirs = [subfolder]
        else:
            matching_dirs = [d for d in training_dirs if subfolder in d]
            if matching_dirs:
                training_dirs = matching_dirs
            else:
                logger.warning(f"Subfolder '{subfolder}' not found in training directories")
                return []

    all_models = []

    for training_dir in training_dirs:
        training_path = os.path.join(input_dir, training_dir)
        paired = _get_paired_tflite_files(training_path)

        uint8_file = paired['uint8']
        float32_file = paired['float32']

        # Determine which variant to use as the "primary" for listing / metadata
        # Prefer uint8 for model card, fall back to float32
        primary_file = uint8_file or float32_file
        if primary_file is None:
            continue  # no usable tflite in this directory

        primary_path = os.path.join(training_path, primary_file)
        float32_path = os.path.join(training_path, float32_file) if float32_file else None
        uint8_path = os.path.join(training_path, uint8_file) if uint8_file else None

        # Skip excluded models (by directory name)
        if exclude_model:
            exclude_list = [exclude_model] if isinstance(exclude_model, str) else exclude_model
            if any(excl in training_dir for excl in exclude_list):
                if debug:
                    logger.info(f"Skipping excluded model directory: {training_dir}")
                continue

        # Filter by model_list
        if model_list:
            match_found = any(
                item == primary_file or item == training_dir or item in f"{training_dir}/{primary_file}"
                for item in model_list
            )
            if not match_found:
                continue

        # Skip if primary file doesn't exist or is empty
        if not os.path.exists(primary_path) or os.path.getsize(primary_path) == 0:
            continue

        # Verify the primary model can be loaded
        if not is_valid_tflite_model(primary_path):
            continue

        try:
            model_size = os.path.getsize(primary_path) / 1024
            model_type, parameters_count = get_model_metadata(primary_path)

            # IoT compatibility: flag based on whether uint8 is available
            is_iot_compat = (uint8_file is not None)

            # Filter by IoT compatibility if requested
            if iot_compat and not is_iot_compat:
                if debug:
                    logger.info(f"Skipping non-IoT model (no uint8 variant): {training_dir}")
                continue

            # Filter by quantization if requested
            if quantized_only and "(quant)" not in model_type:
                continue

            # Build the model name from primary
            model_entry = {
                'path': primary_path,
                'path_uint8': uint8_path,
                'path_float32': float32_path,
                'name': primary_file,
                'uint8_name': uint8_file,
                'float32_name': float32_file,
                'directory': training_dir,
                'size_kb': model_size,
                'type': model_type,
                'parameters': parameters_count,
            }

            all_models.append(model_entry)

        except Exception as e:
            logger.warning(f"Error processing model {training_dir}: {e}")
            continue

    return all_models


# ── Dataset Loading ───────────────────────────────────────────────────────

def _decode_bench_image(image_path, label, fname, target_h, target_w,
                        grayscale, is_augmented=False):
    """Decode and resize a single benchmark image."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imread(image_path, flag)
    if img is None or img.size == 0:
        return None
    img = cv2.resize(img, (target_w, target_h))
    if grayscale and img.ndim == 2:
        img = np.expand_dims(img, axis=-1)
    elif not grayscale and img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return (img, label, fname, is_augmented)


_held_out = None   # (parameters, (test_data, names, sources, hash)) of the last load_held_out_test()


def load_held_out_test(num_samples=0):
    """
    Test side of the split that train.py uses: real originals, each once, never trained on.

    Returns (test_data, names, sources, split hash). test_data has the same tuples as
    load_test_dataset_with_labels(). num_samples > 0 takes a random but fixed subset.
    """
    global _held_out
    from utils import multi_source_loader as loader

    current = (params.NB_CLASSES, params.INPUT_CHANNELS, params.INPUT_WIDTH, params.INPUT_HEIGHT)
    if _held_out is None or _held_out[0] != current:
        loader.get_data_splits()
        # With EXCLUDE_SOURCES, the test set still covers every source
        images, labels, names, sources = loader.get_last_split("test_all_sources")
        test_data = [(x, int(y), os.path.splitext(n)[0], False) for x, y, n in zip(images, labels, names)]
        _held_out = (current, (test_data, names, sources, loader.split_hash("test_all_sources")))

    test_data, names, sources, digest = _held_out[1]
    if 0 < num_samples < len(test_data):
        rows = np.sort(np.random.default_rng(0).choice(len(test_data), num_samples, replace=False))
        return [test_data[i] for i in rows], names[rows], sources[rows], digest
    return test_data, names, sources, digest


def trained_on_same_split(model_path, digest):
    """Whether run.json says that this model was trained with the split of this test set.

    None when there is no run.json (models made before it existed): the test images may
    then have been in the training data.
    """
    for folder in list(Path(model_path).resolve().parents)[:2]:
        record = folder / "run.json"
        if record.is_file():
            with open(record, encoding="utf-8") as f:
                splits = json.load(f).get("splits", {})
            return splits.get("test_all_sources", {}).get("hash") == digest
    return None


def load_test_dataset_with_labels(num_samples=0, use_all_datasets=True):
    """
    Load test dataset with proper labels, tracking original filenames.
    Returns: list of (image_array, true_label, filename_no_ext, is_augmented) tuples
    """
    global _cached_test_data, _cached_test_data_params

    current_params = (use_all_datasets, params.NB_CLASSES, params.INPUT_CHANNELS,
                      params.INPUT_WIDTH, params.INPUT_HEIGHT)

    # Check in-memory cache
    if _cached_test_data is not None and _cached_test_data_params == current_params:
        test_data = list(_cached_test_data)
        if num_samples > 0 and len(test_data) > num_samples:
            np.random.shuffle(test_data)
            test_data = test_data[:num_samples]
            logger.info(f"📊 Using cached test dataset ({len(test_data)} test samples, limited)")
        else:
            logger.info(f"📊 Using cached test dataset (ALL {len(test_data)} available test samples)")
        return test_data

    # Generate cache key
    sources_fingerprint = json.dumps(
        [{k: v for k, v in s.items()} for s in params.DATA_SOURCES],
        sort_keys=True,
    )
    cache_str = (f"{sources_fingerprint}|classes={params.NB_CLASSES}"
                 f"|channels={params.INPUT_CHANNELS}"
                 f"|w={params.INPUT_WIDTH}|h={params.INPUT_HEIGHT}"
                 f"|all={use_all_datasets}"
                 f"|content={source_content_signature(params.DATA_SOURCES)}")
    cache_key = hashlib.md5(cache_str.encode()).hexdigest()[:12]
    cache_dir = getattr(params, "DATASET_CACHE_DIR", ".dataset_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"bench_cache_{cache_key}.npz")

    # Try disk cache
    if os.path.exists(cache_path):
        try:
            logger.info(f"📊 Loading dataset from fast disk cache ({cache_path})...")
            data = np.load(cache_path, allow_pickle=True)
            images, labels, fnames, is_augmented = data["images"], data["labels"], data["fnames"], data["is_augmented"]
            test_data = list(zip(images, labels, fnames, is_augmented))
            _cached_test_data = list(test_data)
            _cached_test_data_params = current_params
            if num_samples > 0 and len(test_data) > num_samples:
                np.random.shuffle(test_data)
                test_data = test_data[:num_samples]
                logger.info(f"  Using {len(test_data)} test samples (limited)")
            else:
                logger.info(f"  Using ALL {len(test_data)} available test samples")
            return test_data
        except Exception as e:
            logger.warning(f"Could not load disk cache: {e}. Rebuilding...")

    logger.info("📊 Loading test dataset with labels from disk...")

    tasks = []
    h = params.INPUT_HEIGHT
    w = params.INPUT_WIDTH
    grayscale = params.USE_GRAYSCALE

    for source_config in params.DATA_SOURCES:
        is_augmented_flag = source_config.get('is_synthetic', False)
        source_type = source_config.get('type', '')
        source_path = source_config.get('path', '')

        if source_type == 'label_file':
            labels_file = source_config.get('labels', 'labels.txt')
            label_file_path = os.path.join(source_path, labels_file)
            images_dir = os.path.join(source_path, 'images')
            if not os.path.exists(label_file_path) or not os.path.exists(images_dir):
                logger.debug(f"Source {source_path} missing labels or images dir.")
                continue
            with open(label_file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            for raw in lines:
                line = raw.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split('\t') if '\t' in line else line.split()
                if len(parts) < 2:
                    continue
                fname, label_str = parts[0], parts[1]
                try:
                    label = int(label_str)
                except ValueError:
                    continue
                if label < 0 or label >= params.NB_CLASSES:
                    continue
                img_path = os.path.join(images_dir, fname)
                if not os.path.exists(img_path):
                    continue
                tasks.append((img_path, label, os.path.splitext(fname)[0], is_augmented_flag))

        elif source_type == 'folder_structure':
            for class_label in range(params.NB_CLASSES):
                class_dir = os.path.join(source_path, str(class_label))
                if not os.path.exists(class_dir):
                    continue
                for fn in os.listdir(class_dir):
                    if not any(fn.lower().endswith(e) for e in ('.jpg', '.jpeg', '.png', '.bmp')):
                        continue
                    img_path = os.path.join(class_dir, fn)
                    tasks.append((img_path, class_label, os.path.splitext(fn)[0], is_augmented_flag))

    test_data = []
    if tasks:
        n_workers = min(8, os.cpu_count() or 4)
        logger.info(f"  📂 Decoding {len(tasks)} images in parallel...")

        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(_decode_bench_image, path, lbl, fn, h, w, grayscale, aug)
                       for path, lbl, fn, aug in tasks]
            done = 0
            for f in as_completed(futures):
                res = f.result()
                if res is not None:
                    test_data.append(res)
                done += 1
                if done % max(1, len(tasks) // 10) == 0:
                    logger.info(f"    {done}/{len(tasks)} loaded...")

    if not test_data:
        logger.error("No data loaded from any source")
        return []

    np.random.shuffle(test_data)

    # Save to disk cache
    try:
        images_arr = np.array([item[0] for item in test_data])
        labels_arr = np.array([item[1] for item in test_data])
        fnames_arr = np.array([item[2] for item in test_data])
        is_augmented_arr = np.array([item[3] for item in test_data])
        np.savez_compressed(cache_path, images=images_arr, labels=labels_arr,
                            fnames=fnames_arr, is_augmented=is_augmented_arr)
        logger.info(f"💾 Saved {len(test_data)} images to fast disk cache: {cache_path}")
    except Exception as e:
        logger.warning(f"Could not save disk cache: {e}")

    _cached_test_data = list(test_data)
    _cached_test_data_params = current_params

    if num_samples > 0 and len(test_data) > num_samples:
        test_data = test_data[:num_samples]
        logger.info(f"  Using {len(test_data)} test samples (limited)")
    else:
        logger.info(f"  Using ALL {len(test_data)} available test samples")

    return test_data


# ── Parameter Configuration ───────────────────────────────────────────────

def configure_parameters_for_model(model_name_or_dir, override_classes=None,
                                    override_color=None):
    """
    Adjust globals in parameters.py for the specific model.
    Manual overrides from CLI take absolute precedence.
    """
    name_upper = str(model_name_or_dir).upper()
    changed = False

    # 1. Handle NB_CLASSES
    if override_classes is not None:
        if params.NB_CLASSES != override_classes:
            params.NB_CLASSES = override_classes
            changed = True
    elif '100CLS' in name_upper and params.NB_CLASSES != 100:
        params.NB_CLASSES = 100
        changed = True
    elif '10CLS' in name_upper and params.NB_CLASSES != 10:
        params.NB_CLASSES = 10
        changed = True

    # 2. Handle INPUT_CHANNELS / COLOR
    new_channels = params.INPUT_CHANNELS
    if override_color is not None:
        new_channels = 1 if override_color == 'gray' else 3
    elif 'GRAY' in name_upper:
        new_channels = 1
    elif 'RGB' in name_upper:
        new_channels = 3

    if params.INPUT_CHANNELS != new_channels:
        params.INPUT_CHANNELS = new_channels
        changed = True

    if changed:
        # Refresh derived parameters
        params.update_derived_parameters()

        # The list of sources depends on NB_CLASSES, not only their label files
        import config.data_sources as data_sources
        params.DATA_SOURCES = importlib.reload(data_sources).DATA_SOURCES

        # Clear the dataset cache
        clear_cache()
        logger.info(f"🔄 Reconfigured test environment for {params.NB_CLASSES} classes "
                    f"in {'Grayscale' if params.USE_GRAYSCALE else 'RGB'}")