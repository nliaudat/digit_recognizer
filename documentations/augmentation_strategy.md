# Augmentation Strategy

**Date:** 2026-06-06  
**Context:** Documentation of the current dual-layer augmentation strategy (static + probability-gated inline).

---

## 1. Architecture Overview

The project uses a **dual augmentation strategy**:

| Layer | Mechanism | Volume | When Applied |
|---|---|---|---|
| **Static** | Pre-generated images via `generate_augmented_dataset.py` (OpenCV/NumPy) | 72,000 images | Generated offline, loaded from disk |
| **Static Mixup** | Pre-generated mixup variants via `generate_augmented_dataset.py` | 11,300 images | Generated offline, loaded from disk |
| **Inline** | `tf.keras.Sequential` pipeline in `utils/augmentation.py` (TensorFlow ops) | Applied with **p=0.3** per-image probability (~53k of 176k images/epoch) | Every epoch |

### Data Flow

```
Multi-source loader (load_combined_dataset)
  ├── Real datasets (Tenth, real_integra, GWF, failed_predictions)
  ├── Static augmentation (pre-augmented images, 72,000)
  ├── Static mixup (pre-augmented mixup, 11,300)
  │
  └── ~30% of images → inline pipeline (rotation, zoom, shift, brightness, contrast, noise)
      ~70% of images → pass through unchanged
```

### Rationale for Probability Gate

The `_maybe_augment_one_image()` wrapper in `utils/augmentation.py` gates augmentation with a per-image `tf.random.uniform() < probability` check:

- **Static datasets** provide heavy diversity with 12 transform types at strong intensities
- **Inline** provides epoch-to-epoch re-randomization preventing memorization of fixed static variants
- At **p=0.3**, only ~53k of 176k images are processed per epoch → **70% overhead reduction**
- The model sees a mix of fresh re-randomizations + original images each epoch
- Backward compatible: defaults to 1.0 for existing behavior

---

## 2. Current Configuration

### Inline Augmentation (`config/augmentation.py`)

| Parameter | Value | Notes |
|---|---|---|
| `USE_DATA_AUGMENTATION` | `True` | Inline pipeline enabled |
| `AUGMENTATION_PROBABILITY` | `0.3` | 30% of images augmented per epoch |
| `AUGMENTATION_ROTATION_RANGE` | `3.0` | ±3° (increased from ±1.15° for parity with static's ±5°) |
| `AUGMENTATION_ZOOM_RANGE` | `0.1` | ±10% |
| `AUGMENTATION_WIDTH_SHIFT_RANGE` | `0.03` | ±3% (was 0.0 — newly enabled) |
| `AUGMENTATION_HEIGHT_SHIFT_RANGE` | `0.03` | ±3% (was 0.0 — newly enabled) |
| `AUGMENTATION_BRIGHTNESS_RANGE` | `[0.9, 1.1]` | ±10% |
| `AUGMENTATION_CONTRAST_RANGE` | `0.1` | ±10% (pre-contrast clip removed — now operates on full [0,1] range) |
| `AUGMENTATION_HORIZONTAL_FLIP` | `False` | Correctly disabled |
| `AUGMENTATION_VERTICAL_FLIP` | `False` | Correctly disabled |
| `AUGMENTATION_POLARITY_INVERSION` | `False` | Disabled — covered by the static set, half of it inverted |
| `USE_MIXUP` | `False` | Covered by static_mixup dataset |
| `USE_CUTMIX` | `False` | Not relevant for digit classification |
| `USE_RANDOM_ERASING` | `False` | Not relevant for digit classification |

### Pre-Contrast Clip Removal

The `pre_contrast_clip` Lambda layer that clamped input to [0.1, 0.9] before contrast was **removed** from `utils/augmentation.py`. It was weakening the contrast transform by compressing dynamic range. The existing `final_value_clamp` at the pipeline end guarantees valid [0, 1] output.

### Polarity Inversion Disabled Inline

`AUGMENTATION_POLARITY_INVERSION = False` because half of the static augmented images are already inverted. Inline polarity inversion would add computational cost for little gain.

### Gaussian Noise

Kept at σ=0.001 (negligible). The static dataset already provides noise at σ=0.05, p=0.5. The inline noise serves only as a numerical stability measure to prevent dead neurons.

---

## 3. Static Augmentation (`datasets/tools/static_augmentation.py`)

### Default Configuration (from `augmentation_params_Tenth-of-step-of-a-meter-digit.json`)

| Transform | Enabled | Probability | Range |
|---|---|---|---|
| Rotation | ✅ | 0.3 | ±5° |
| Zoom | ✅ | 0.3 | ±10% |
| Shift | ✅ | 0.4 | ±5% |
| Shear | ✅ | 0.3 | ±10% |
| Brightness | ✅ | 0.3 | [0.9, 1.1] |
| Contrast | ✅ | 0.3 | [0.9, 1.1] |
| Color Jitter | ✅ | 0.9 | ±0.2 |
| Gaussian Noise | ✅ | 0.5 | σ=0.05 |
| Random Crop | ✅ | 0.2 | 90% |
| Perspective | ✅ | 0.3 | scale=0.1 |
| Flashlight | ✅ | 0.3 | intensity=0.8 |
| Polarity Inversion | ✅ | 0.5 | flip 1.0-x |

### Sources and Shares (`generate_augmented_dataset.py`)

```
python datasets/tools/generate_augmented_dataset.py                # both sets
python datasets/tools/generate_augmented_dataset.py --only static  # or mixup
```

- **Sources:** every real dataset of `config/data_sources.py` except `failed_predictions_*`. A new dataset is picked up from there; one without a 10-class label file stops the run.
- **Share:** labelled images x weight, computed separately for `labels_10` and `labels_100`, because the weights differ.
- **Size:** 72,000 images (`--total`). A source with fewer images than its share gets several copies of each; a larger one gets one copy of a random part.
- **Inversion:** half of the copies are polarity-inverted.
- **Labels:** taken from the label files of the originals, not from the file names.
- **Seed:** the same seed gives the same images.

Settings come from `augmentation_params_<source>.json`, or from the `real_integra` file for a source without one. The multiplier in these files is not used by this script.

---

`generate_offcentre_blur_datasets.py` makes the off-centre and blurred sets, 14,500 images each, from the same sources with the same shares.

---

## 4. Static Mixup (`generate_augmented_dataset.py --only mixup`)

| Parameter | Value |
|---|---|
| Images | 11,300, shared like the static set |
| Alpha | 0.2 |
| Partner | Same source, reading at most one tenth away (9.9 and 0.0 are neighbours); same digit if there is no 100-class label |
| Label | That of the image with the larger share |

---

## 5. Effective Image Counts — Verified

From `config/data_sources.py` — all calculations verified:

```
# Dataset                        Raw     Weight   Effective   Verified?
# ------------------------------ ------- -------- ----------- --------------------
# Tenth-of-step-of-a-meter-digit  22 653   x 2.5    56 633     ✅ 22,653 × 2.5 = 56,632.5 → 56,633
# real_integra_bad_predictions     1 867   x 5.0     9 335     ✅ 1,867 × 5.0 = 9,335
# real_integra                     1 873   x 3.0     5 619     ✅ 1,873 × 3.0 = 5,619
# failed_predictions_{N}           4 371   x 5.0    21 855     ✅ 4,371 × 5.0 = 21,855
# static_augmentation             70 632   x 1.0    70 632     ✅
# static_augmentation_mixup       11 301   x 0.8     9 041     ✅ 11,301 × 0.8 = 9,040.8 → 9,041
# GWF_watermeter                     832   x 4.0     3 328     ✅ 832 × 4.0 = 3,328
# ------------------------------ ------- -------- ----------- --------------------
# TOTAL                                           176 443     ✅ Sum = 176,443
```

**Note on weight semantics:** Weights > 1.0 use `np.random.choice` with replacement (multi_source_loader.py lines 72-77), meaning the "effective" count is an **expected value**, not a fixed number. Each training run gets a slightly different random sample. For `failed_predictions` (4,371 raw × 5.0 = 21,855), the per-run variance is approximately ±√(4371 × 5 × 0.2) ≈ ±66 samples.

---

## 6. Known Caveats (Not Yet Fixed)

These are documented for future improvement. None are critical, but addressing them would improve augmentation quality.

### static_augmentation.py

| # | Caveat | Severity |
|---|---|---|
| 1 | **Float→uint8 truncation.** `(image * 255).astype(np.uint8)` truncates fractional parts. | **Low** |
| 2 | **Contrast in BGR space.** Per-channel mean on BGR, not perceptual luminance. | **Very Low** |

### Static mixup

| # | Caveat | Severity |
|---|---|---|
| 3 | **No polarity inversion on mixup outputs.** | **Medium** |
| 4 | **The second image of a blend may be a validation or test image.** The file name gives only the first. | **Medium** |

---

## 7. Files Modified During This Review

| File | Change |
|---|---|
| `config/augmentation.py` | Added `AUGMENTATION_PROBABILITY = 0.3`. Shift enabled (±3%). Rotation increased (→±3°). Polarity inversion disabled (handled by static). |
| `utils/augmentation.py` | Added `_maybe_augment_one_image()` with probability gate. Removed pre-contrast clip. Wired into `setup_augmentation_for_training()`. |
| `config/data_sources.py` | Added docstring explaining the probability-gated inline augmentation strategy. |