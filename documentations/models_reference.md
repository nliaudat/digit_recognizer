# Model reference

Specifics and measured results of every model in `models/`, as of 2026-12-26. Input is 32×20 pixels, 1 or 3 channels. Output is 10 classes (digits 0–9) or 100 classes (0.0–9.9).

## Read this before comparing numbers

- **December 2026 runs** are the files in [`exported_models/`](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models). Their accuracy is held out: each original image, with its copies, is on one side of the split ([`grouped_split.py`](../utils/grouped_split.py)). The pictures still come from the meters seen in training. Source: `run.json` in each run folder.
- **Older results are not held-out scores** and are higher for that reason: the benchmark evaluated every image of every data source, training images included. Their run folders are no longer in the repository (see the git history).
  - *July 2026*: RGB, TQT, 111,646 images (10 classes) or 115,055 (100). Source: `model_comparison.csv`; the [100-class one](../exported_models/100cls_RGB/test_results/model_comparison.csv) is still in the repository.
  - *April 2026*: grayscale and RGB, QAT or logits, 57,207 or 60,614 images. Source: `digit-recognizer-paper/softmax_vs_logits/model_studied/`.
- No model has been measured on an ESP32 in these tables; inferences per second are on the PC.
- **Run** gives the training method, the output head (from the folder name) and the date stamp (MMDD_HHMM).
- **Real only %** is float32 accuracy on the non-synthetic images.
- **Parameters** below are Keras totals built from the current source. The `Parameters` column of the benchmark CSVs is several times larger because it adds up the elements of the TFLite tensors it can read, not only weights; do not use it.
- The benchmark CSVs label some softmax exports as "logits". The folder name is used here.

## Summary: December 2026, 10 classes

RGB, TQT, softmax, uint8 TFLite, 9,841 held-out images. One training run per model, so differences of a few tenths may be chance.

| Model | Size KB | Test % |
|---|---|---|
| v48 teacher (PC only) | 5672.7 | 98.19 † |
| [v43](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v43_10cls_RGB_TQT_SOFTMAX_1225_2022_2) | 137.5 | 98.00 |
| [v37 teacher](https://github.com/nliaudat/digit_recognizer/tree/04cdef416b/exported_models/10cls_RGB/digit_recognizer_v37_teacher_10cls_RGB_TQT_SOFTMAX_1228_1412) (PC only) | 6705.0 | 97.85 † |
| [v46](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v46_10cls_RGB_TQT_SOFTMAX_1225_2023) | 94.9 | 97.85 |
| [v16](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v16_10cls_RGB_TQT_SOFTMAX_1225_2027) | 128.0 | 97.55 |
| [v24](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v24_10cls_RGB_TQT_SOFTMAX_1225_2027) | 68.9 | 96.92 |
| [v40](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v40_10cls_RGB_TQT_SOFTMAX_1225_2025) | 50.4 | 96.86 |
| [v23](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v23_10cls_RGB_TQT_SOFTMAX_1224_1547) | 61.7 | 96.72 * |
| [v3](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v3_10cls_RGB_TQT_SOFTMAX_1224_1548) | 37.3 | 95.78 * |

\* Trained on 2026-12-24, without the off-centre and blurred training sets, and tested on the split of that day: same size, not exactly the same pictures.

† Trained on 127,311 images against 128,430 for the runs without a mark, and tested on 9,843 pictures, not exactly the same ones.

A [later v43 run](../exported_models/10cls_RGB/digit_recognizer_v43_10cls_RGB_TQT_SOFTMAX_1229_1351) also trained on the `public_meters` set (150,882 training images) and scores 97.61 % at 137.0 KB on 16,855 pictures. The test set is different, so it is not in this table and its figure cannot be compared with those above.

## Summary: December 2026, 100 classes

Same export, 5,537 held-out images. "Within 0.1" also counts an answer one step away. All four used the `onecycle` recipe for up to 60 epochs, without the off-centre and blurred sets.

Each figure is the mean of three training runs (seeds 1, 2 and 3). v24 and v46 are level: the gap between them is smaller than the spread between runs of the same model.

| Model | Size KB | Exact %, mean | Exact %, lowest to highest | Within 0.1 %, mean | Run of each seed |
|---|---|---|---|---|---|
| v24 | 434.5 | 80.94 | 80.60 to 81.27 | 98.05 | [1](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v24_100cls_RGB_TQT_SOFTMAX_1225_2032), [2](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v24_100cls_RGB_TQT_SOFTMAX_1226_0918), [3](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v24_100cls_RGB_TQT_SOFTMAX_1226_0918_2) |
| v46 | 105.8 | 80.78 | 80.17 to 81.22 | 98.06 | [1](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v46_100cls_RGB_TQT_SOFTMAX_1225_2032), [2](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v46_100cls_RGB_TQT_SOFTMAX_1226_0917), [3](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v46_100cls_RGB_TQT_SOFTMAX_1226_0917_2) |
| v16 | 138.9 | 80.34 | 80.08 to 80.80 | 97.77 | [1](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v16_100cls_RGB_TQT_SOFTMAX_1225_2030), [2](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v16_100cls_RGB_TQT_SOFTMAX_1226_0916), [3](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v16_100cls_RGB_TQT_SOFTMAX_1226_0917) |
| v40 | 57.1 | 79.03 | 78.69 to 79.39 | 97.28 | [1](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v40_100cls_RGB_TQT_SOFTMAX_1225_2032), [2](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v40_100cls_RGB_TQT_SOFTMAX_1226_0917), [3](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v40_100cls_RGB_TQT_SOFTMAX_1226_0918) |

v43 is not in this table. Its three runs ([seed 1](../exported_models/100cls_RGB/digit_recognizer_v43_100cls_RGB_TQT_SOFTMAX_1228_1257), [seed 2](../exported_models/100cls_RGB/digit_recognizer_v43_100cls_RGB_TQT_SOFTMAX_1228_1259), [seed 3](../exported_models/100cls_RGB/digit_recognizer_v43_100cls_RGB_TQT_SOFTMAX_1228_1259_2)) also trained on the off-centre and blurred sets (156,598 training images against 130,813) and were tested on 5,538 images, so their figures cannot be ranked against the ones above: 81.00 % exact (80.70 to 81.18), 98.05 % within 0.1, 148.4 KB.

The [v37 teacher](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v37_teacher_100cls_RGB_TQT_SOFTMAX_0709_1625) (PC only, 6.8 MB) is also in the folder. It is a July run with a different split, so its figure is not listed here.

## Which to use

| Need | Model | Why (December 2026) |
|---|---|---|
| Best accuracy, 10 classes, on ESP32 | v43 | 98.0 % at 137.5 KB |
| Accuracy for the size | v46 | 97.8 % at 94.9 KB |
| Small, 10 classes | v40 | 96.9 % at 50.4 KB |
| Smallest | v3 | 95.8 % at 37.3 KB |
| 100 classes | v46 | 80.8 % exact, 98.1 % within 0.1 (mean of three runs), at 105.8 KB: level with v24 at a quarter of the size |
| Grayscale | v16 or v19 (10 classes) | 98.4 % in April (not held out); nothing newer |
| Distillation teacher | v48, to be tried | 98.2 % at 10 classes, against 97.9 % for v37 on the same pictures and 98.0 % for v43. No student has been distilled from it yet. [v48](#v48-position-aware-teacher) |

None of the December files has been run on a chip.

## Summary: July 2026, 10 classes (best run per model)

| Model | Run | Size KB | uint8 % | Float32 % | Inf/s (PC) |
|---|---|---|---|---|---|
| v37 | TQT softmax 0709_1625 | 6705 | 99.62 | 99.62 | 171 |
| v16 | TQT logits 0710_1848 | 127.7 | 99.41 | 99.42 | 2175 |
| v35 | TQT softmax 0703_1605 | 372.9 | 99.26 | 99.27 | 1139 |
| v39 | TQT softmax 0707_1630 | 134.4 | 99.23 | 99.22 | 1657 |
| v16 | distilled softmax 0715_1818 | 128.0 | 99.19 | 99.20 | 639 |
| v38 | TQT logits 0710_1645 | 121 | 99.11 | 99.13 | 1998 |
| v40 | TQT logits 0711_1043 | 51.5 | 99.05 | 99.06 | 4385 |
| v24 | TQT logits 0710_1850 | 68.7 | 98.73 | 99.25 | 2295 |
| v23 | TQT logits 0710_1702 | 61.4 | 98.55 | 98.56 | 3301 |
| v24 | distilled softmax 0714_2028 | 68.9 | 98.45 | 98.99 | 435 |
| v23 | distilled softmax 0715_1818 | 61.7 | 98.04 | 98.05 | 3122 |
| v3 | TQT logits 0710_1702 | 37 | 97.23 | 97.29 | 3346 |
| v40 | distilled softmax 0714_1829 | 50.4 | 97.20 | 97.31 | 907 |

## Summary: July 2026, 100 classes (best run per model)

| Model | Run | Size KB | uint8 % | Float32 % | Inf/s (PC) |
|---|---|---|---|---|---|
| v37 | TQT softmax 0709_1625 | 6752.4 | 97.94 | 97.98 | 184 |
| v35 | TQT logits 0710_1905 | 386.4 | 97.16 | 97.20 | 1299 |
| v24 | TQT logits 0710_1905 | 434.2 | 96.95 | 97.51 | 917 |
| v23 | TQT softmax 0609_2036 | 427.3 | 96.31 | 96.33 | 895 |
| v16 | TQT logits 0710_1907 | 138.6 | 96.05 | 96.14 | 1767 |
| v39 | TQT logits 0710_1906 | 145 | 95.63 | 95.71 | 1688 |
| v40 | TQT logits 0710_1905 | 428.1 | 95.14 | 95.49 | 938 |
| v38 | TQT logits 0710_1907 | 131.9 | 95.09 | 95.21 | 1791 |
| v41 | TQT softmax 0712_1434 | 137.4 | 11.26 | 93.12 | 566 |
| v42 | TQT softmax 0712_1446 | 195.8 | 7.01 | 94.20 | 851 |

v41 and v42 rank by their broken uint8 exports; their float32 accuracy is 93.12 % and 94.20 %.

## Overview: accuracy and size by classes and colour

Results from before December 2026, not held out.

Each cell is accuracy / file size. RGB figures are uint8 accuracy of the logits exports after TQT. The grayscale columns come from the February 2026 summary.

| Model Name | 10 cls Gray | 10 cls RGB (TQT) | 100 cls Gray | 100 cls RGB | Application / Comment |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v6** | 96.5% / 36.5KB | — | 84.0% / 132.5KB | 89.5% / 160.8KB † | Best balanced IoT model for 10cls Gray, extremely small memory footprint. |
| **v3** | 98.0% / 69.4KB | **97.23% / 37.0KB** | 76.5% / 74.6KB | 82.5% / 45.1KB † | Smallest TQT RGB model. |
| **v7** | 96.6% / 46.7KB | — | 75.4% / 55.5KB | 79.7% / 56.0KB † | Fastest inference speed under 100KB, optimal for speed-critical IoT. |
| **v4** | 98.5% / 61.4KB | — | 82.9% / 69.5KB | 90.7% / 87.1KB † | Excellent accuracy while remaining under 100KB, great all-rounder. |
| **v15** | 99.1% / 79.3KB | — | 85.4% / 86.0KB | 90.5% / 107.4KB † | Best accuracy for models under 100KB in 10-class scenarios. |
| **v17** | 99.0% / 70.7KB | — | 82.6% / 80.2KB | 87.5% / 80.5KB † | Ultra-efficient GhostNet-inspired alternative with solid accuracy. |
| **v16** | 99.2% / 128.6KB | **99.41% / 127.7KB** | 88.4% / 139.5KB | **96.05% / 138.6KB** | Highest accuracy TQT RGB model of the three, excellent under stress. |
| **v18** | 98.9% / 97.1KB | — | 90.2% / 109.4KB | 89.4% / 109.7KB † | New variant with very strong performance hovering around 100KB. |
| **v19** | 98.9% / 131.9KB | — | 91.6% / 145.6KB | 91.4% / 146.0KB † | New high-capacity variant built for challenging 100-class scenarios. |
| **v24** | — | 98.73% / 68.7KB | — | **96.95% / 434.2KB** | Superseded by v40 for 10-class RGB. |
| **v35** | — | 99.26% / 372.9KB § | — | 97.16% / 386.4KB | MobileNetV2 with Squeeze-and-Excitation. Most accurate of the listed 100-class RGB models, but large. |
| **v38** | — | 99.11% / 121.0KB | — | 95.09% / 131.9KB | RepVGG-style: multi-branch training, single-branch inference. Smallest of the unmarked 100-class figures. |
| **v39** | — | 99.17% / 134.1KB | — | 95.63% / 145.0KB | Gated multi-scale depthwise fusion. Close to v16, which is slightly more accurate and smaller. |
| **v40** | — | **99.05% / 51.5KB** | — | 95.14% / 428.1KB | Best all-round TQT RGB model for 10 classes. The 100-class export is much larger. |
| **v41** | — | — | **TBD** / ~135KB | 93.12% float32 / 137.4KB ‡ | Multi-head (tens+units) based on v16 backbone. Decomposes 100-class into two 10-class heads. |
| **v42** | — | — | **TBD** / ~165KB | 94.20% float32 / 195.8KB ‡ | Full soft conditioning hierarchical model. 10 decimal heads weighted by integer classifier probabilities. |
| **original_haverland** | 98.2% / 203.3KB | — | 81.7% / 228.2KB | 83.8% / 228.8KB † | Legacy baseline, superseded by v16 and newer variants. |

100-class RGB figures without a mark are uint8 accuracy of the logits exports in the [100-class benchmark results](../exported_models/100cls_RGB/test_results/model_comparison.csv).

§ Softmax export: the latest 10-class benchmark has no logits export of v35.

† Older result with no export in the latest benchmark; not directly comparable with the unmarked figures.

‡ Float32 accuracy of the softmax export. The uint8 export does not work yet: 11.26% for v41 and 7.01% for v42.

## RGB or grayscale

- **Accuracy and model size are close.** A first Conv2D layer with 32 filters has kernels of shape `(3, 3, channels)`. It combines all input channels into the same 32 feature maps, so the layers after it cost the same.
- **RGB costs more around the model.** There is three times as much image data to resize and normalise, and the input tensor (32 × 20 × 3) takes three times the RAM.
- **For very constrained microcontrollers, prefer grayscale.** The published models and all results since July 2026 are RGB.

See also [ADR-003](adr/ADR-003-grayscale-over-rgb.md).

## Findings across models

- **Logits exports beat softmax exports for the same architecture** after TQT in most July pairs, clearly for v16 (99.41 vs 98.61 at 10 classes, 96.05 vs 93.09 at 100). The exceptions are small: v39 at 10 classes, and v23 at 100 classes where softmax is higher by about 1 point. In April (QAT) the two were close and either could win.
- **Distillation (July, softmax)** raised v16 (98.61 → 99.19), v23 (97.79 → 98.04) and v24 (97.95 → 98.45), but lowered v40 (99.03 → 97.20). None beats the logits export of the same model. These runs also came out unsure: on real held-out images the distilled v16, v24 and v40 have a median confidence of about 0.5 and never reach 0.90, against 82-87 % of the images for the same models trained normally. The cause, a student compared at temperature 1 with softened targets, was fixed on 2026-12-23. No model has been distilled again since.
- **Quantization cost** is below 0.1 point for most models. Exceptions: v24 (the `DIV` problem), v40 at 100 classes (about 0.35), v41 and v42 (broken).
- **ESP-DL files for the original ESP32** (`*_esp32.espdl`) made before 2026-12-23 are float models, because esp-ppq does not know a target of that name. Export them again with `quantize_espdl.py`. The `esp32s3`, `esp32p4` and TFLite files are not affected.
- **100 classes is much harder** for small models: April grayscale accuracy ranges from about 76 % to 95 %.

## Models

### v3: channel-adaptive small CNN

**Source:** [`models/digit_recognizer_v3.py`](../models/digit_recognizer_v3.py)

**Parameters:** RGB 27,229 (10 classes), 31,639 (100). Grayscale 53,850 (10), 56,820 (100).

- RGB: SeparableConv2D(16) → Conv2D 24, 32, 48 → GAP → Dense(48). Max-pooling after the first two convolutions. No batch norm, no dropout.
- Grayscale: Conv2D 16, 32, 48, 64 with batch norm and dropout 0.1–0.3 → Dense 64 (BN, dropout 0.4) → Dense 32.
- ReLU followed by ReLU6.

Smallest RGB export of July (37 KB). Not published on Hugging Face (author's decision).

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 10 | TQT logits 0710_1702 | 37 | 97.29 | 99.36 | 97.23 | 3346 |
| 10 | TQT softmax 0607_1315 | 37.4 | 97.05 | 99.52 | 96.99 | 4424 |

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | QAT softmax 0404_1638 | 69.4 | 96.62 | 3342 |
| 10 | Gray | standard logits 0406_1120 | 69.1 | 96.57 | 3312 |
| 10 | RGB | retrained | 38.4 | 97.88 | 3647 |
| 10 | RGB | standard | 38.4 | 96.61 | 3363 |
| 10 | RGB | standard logits 0406_1142 | 38.2 | 95.85 | 3389 |
| 100 | Gray | standard logits 0406_1125 | 74.4 | 82.28 | 3546 |
| 100 | Gray | QAT softmax 0404_1639 | 74.6 | 80.78 | 3554 |
| 100 | RGB | standard | 45.1 | 82.51 | 3313 |
| 100 | RGB | standard logits 0406_1149 | 44.9 | 81.91 | 3350 |

### v4: plain CNN without batch norm

**Source:** [`models/digit_recognizer_v4.py`](../models/digit_recognizer_v4.py)

**Parameters:** RGB 66,749 (10 classes), 73,319 (100). Grayscale 50,862 (10), 56,712 (100).

- RGB: SeparableConv2D(24) → Conv2D 40, 56, 64 → GAP → Dense(72).
- Grayscale: Conv2D 20, 36, 48, 56 → GAP → Dense(64).
- ReLU6, no batch norm. It is the base of the v23/v24 backbone.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | standard logits 0406_1225 | 62.2 | 97.29 | 3912 |
| 10 | Gray | QAT softmax 0404_1935 | 62.5 | 97.27 | 3914 |
| 10 | RGB | retrained | 79.4 | 99.24 | 3584 |
| 10 | RGB | standard | 78.3 | 98.48 | 3196 |
| 10 | RGB | standard logits 0406_1238 | 79.1 | 97.38 | 3416 |
| 100 | Gray | QAT softmax 0404_2022 | 70.5 | 85.34 | 4104 |
| 100 | Gray | standard logits 0406_1302 | 70.3 | 85.21 | 4115 |
| 100 | RGB | standard | 87.1 | 90.66 | 3244 |
| 100 | RGB | standard logits 0406_1248 | 87.9 | 85.51 | 3339 |

### v6: ESP-DL friendly CNN

**Source:** [`models/digit_recognizer_v6.py`](../models/digit_recognizer_v6.py)

**Parameters:** RGB 37,468 (10 classes), 142,772 (100). Grayscale 27,438 (10), 114,876 (100).

- Regular Conv2D and plain ReLU only. No batch norm, no SeparableConv2D.
- Width depends on the class count. RGB 10 classes: 28, 42, 56 → Dense 72. RGB 100: 36, 56, 72, 80 → Dense 144 → Dense 96.
- Grayscale 10: 24, 36, 48 → Dense 64 (dropout 0.1). Grayscale 100: 32, 48, 64, 72 → Dense 128 → Dense 96 (dropout 0.2).

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | QAT softmax 0404_2139 | 36.5 | 93.95 | 2858 |
| 10 | Gray | standard logits 0406_1320 | 36.2 | 93.57 | 2854 |
| 10 | RGB | standard | 46.9 | 95.40 | 2332 |
| 10 | RGB | standard logits 0406_1354 | 46.6 | 92.70 | 2318 |
| 100 | Gray | QAT softmax 0404_2251 | 132.5 | 84.67 | 1383 |
| 100 | Gray | standard logits 0406_1400 | 132.2 | 84.66 | 1388 |
| 100 | RGB | standard | 160.8 | 89.47 | 1087 |
| 100 | RGB | standard logits 0406_1435 | 160.5 | 84.97 | 1037 |

### v7: depthwise separable middle block

**Source:** [`models/digit_recognizer_v7.py`](../models/digit_recognizer_v7.py)

**Parameters:** RGB 35,578 (10 classes), 42,148 (100). Grayscale 35,074 (10), 41,644 (100).

- Conv2D(28) → depthwise 3×3 + pointwise 48 → Conv2D(64) → GAP → Dense(72), dropout 0.2.
- Plain ReLU, no batch norm.
- RGB input uses the same builder as grayscale.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | standard logits 0406_1422 | 46.5 | 95.32 | 4268 |
| 10 | Gray | QAT softmax 0405_0029 | 46.7 | 94.99 | 4285 |
| 10 | RGB | standard | 47.2 | 96.63 | 4252 |
| 10 | RGB | standard logits 0406_1520 | 47.0 | 95.22 | 4167 |
| 100 | Gray | QAT softmax 0405_0137 | 55.5 | 80.63 | 4552 |
| 100 | Gray | standard logits 0406_1545 | 55.3 | 75.75 | 4555 |
| 100 | RGB | standard | 56.0 | 79.70 | 4165 |
| 100 | RGB | standard logits 0406_1632 | 55.8 | 79.37 | 4176 |

### v15: small residual network

**Source:** [`models/digit_recognizer_v15.py`](../models/digit_recognizer_v15.py)

**Parameters:** RGB 84,345 (10 classes), 89,475 (100). Grayscale 64,970 (10), 69,380 (100).

- Entry convolution (separable, 20 filters for RGB; Conv2D 16 for grayscale), two residual blocks (RGB 36 and 64; gray 32 and 56), GAP, Dense (56 or 48).
- Batch norm and ReLU6.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | standard logits 0406_1534 | 79.1 | 97.81 | 2974 |
| 10 | Gray | QAT softmax 0405_0258 | 79.3 | 97.79 | 2939 |
| 10 | RGB | standard | 100.0 | 98.41 | 2201 |
| 10 | RGB | standard logits 0406_1622 | 99.8 | 98.12 | 2210 |
| 100 | Gray | QAT softmax 0405_0506 | 86 | 88.28 | 2925 |
| 100 | Gray | standard logits 0406_1722 | 85.8 | 87.21 | 2920 |
| 100 | RGB | standard | 107.4 | 90.45 | 2407 |
| 100 | RGB | standard logits 0406_1802 | 107.1 | 88.18 | 2417 |

### v16: MobileNetV2 inverted residuals

**Source:** [`models/digit_recognizer_v16.py`](../models/digit_recognizer_v16.py)

**Parameters:** RGB 76,026 (10 classes), 84,756 (100). Grayscale 75,738 (10), 84,468 (100).

- Conv2D(16) → 5 inverted residuals (out, expansion, stride): (24,4,2) (24,4,1) (40,4,2) (40,6,1) (56,6,1) → 1×1 Conv(96) → GAP → Dense.
- Batch norm and ReLU6, TFLite built-in operators only.
- Same structure as `_backbone_v16.py`, which v41 and v42 use.

Highest uint8 accuracy among the July models below 150 KB, for both 10 and 100 classes. Published on Hugging Face (10 and 100 classes).

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 10 | TQT logits 0710_1848 | 127.7 | 99.42 | 99.84 | 99.41 | 2175 |
| 10 | TQT softmax 0610_2030 | 128.1 | 98.62 | 99.84 | 98.61 | 2394 |
| 10 | distilled softmax 0715_1818 | 128.0 | 99.20 | 99.72 | 99.19 | 639 |
| 100 | TQT logits 0710_1907 | 138.6 | 96.14 | 98.26 | 96.05 | 1767 |
| 100 | TQT softmax 0610_2030 | 138.9 | 93.21 | 97.37 | 93.09 | 2259 |

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | QAT softmax 0405_0534 | 129.6 | 98.48 | 2117 |
| 10 | Gray | standard logits 0406_1635 | 129.3 | 98.45 | 2117 |
| 10 | RGB | distilled | 129.8 | 99.34 | 2249 |
| 10 | RGB | standard | 128.8 | 99.18 | 1893 |
| 10 | RGB | standard logits 0406_1828 | 129.6 | 98.33 | 1925 |
| 100 | Gray | standard logits 0406_1911 | 140.2 | 91.81 | 2104 |
| 100 | Gray | QAT softmax 0405_0901 | 140.5 | 90.81 | 2091 |
| 100 | RGB | standard | 139.7 | 93.41 | 2126 |
| 100 | RGB | standard logits 0406_2038 | 140.5 | 91.30 | 2204 |

### v17: GhostNet

**Source:** [`models/digit_recognizer_v17.py`](../models/digit_recognizer_v17.py)

**Parameters:** RGB 26,138 (10 classes), 33,428 (100). Grayscale 25,850 (10), 33,140 (100).

- Ghost modules (half the channels from 1×1 conv, half from depthwise). Blocks 24 (stride 2), 32, 40 (stride 2), 48 → head 80 → GAP.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | QAT softmax 0405_0852 | 70.7 | 97.48 | 2476 |
| 10 | Gray | standard logits 0406_2022 | 70.5 | 96.74 | 2520 |
| 10 | RGB | standard | 71.0 | 98.04 | 2206 |
| 10 | RGB | standard logits 0406_2216 | 70.8 | 97.60 | 2237 |
| 100 | Gray | QAT softmax 0405_1256 | 80.2 | 86.61 | 2463 |
| 100 | Gray | standard logits 0407_0143 | 80 | 86.61 | 2486 |
| 100 | RGB | standard | 80.5 | 87.49 | 2645 |
| 100 | RGB | standard logits 0407_0219 | 80.3 | 86.40 | 2653 |

### v18: deeper GhostNet

**Source:** [`models/digit_recognizer_v18.py`](../models/digit_recognizer_v18.py)

**Parameters:** RGB 42,194 (10 classes), 52,364 (100). Grayscale 41,906 (10), 52,076 (100).

- Ghost blocks 24 (stride 2), 32, 48 (stride 2), 48, 64 → head 112.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | QAT softmax 0405_1324 | 97.1 | 98.04 | 2279 |
| 10 | Gray | standard logits 0406_2240 | 96.9 | 97.88 | 2251 |
| 10 | RGB | standard | 97.4 | 98.39 | 1971 |
| 10 | RGB | standard logits 0407_0212 | 97.2 | 97.80 | 1926 |
| 100 | Gray | QAT softmax 0406_1243 | 109.2 | 87.63 | 2239 |
| 100 | Gray | standard logits 0407_0532 | 109.2 | 87.11 | 2262 |
| 100 | RGB | standard | 109.7 | 89.39 | 2411 |
| 100 | RGB | standard logits 0407_0603 | 109.5 | 88.34 | 2414 |

### v19: wider GhostNet

**Source:** [`models/digit_recognizer_v19.py`](../models/digit_recognizer_v19.py)

**Parameters:** RGB 67,042 (10 classes), 78,652 (100). Grayscale 66,682 (10), 78,292 (100).

- Entry 20 filters, ghost blocks 32 (stride 2), 40, 56 (stride 2), 64, 80 → head 128.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | standard logits 0407_0303 | 131.7 | 98.42 | 1752 |
| 10 | Gray | QAT softmax 0407_1636 | 131.9 | 98.18 | 1764 |
| 10 | RGB | standard logits 0407_0536 | 132.0 | 98.30 | 1676 |
| 10 | RGB | standard | 132.2 | 98.28 | 1704 |
| 100 | Gray | QAT softmax 0406_1317 | 145.3 | 89.83 | 1746 |
| 100 | Gray | standard logits 0407_0903 | 145.4 | 89.78 | 1752 |
| 100 | RGB | standard | 146.0 | 91.42 | 1853 |
| 100 | RGB | standard logits 0407_1011 | 145.7 | 89.93 | 1851 |

### v23: frozen luminance layer + v4-style backbone

**Source:** [`models/digit_recognizer_v23.py`](../models/digit_recognizer_v23.py)

**Parameters:** RGB 50,866 (10 classes), 411,871 (100). Grayscale 50,862 (10), 411,867 (100).

- First layer: frozen 1×1 convolution with BT.601 weights (RGB in, gray inside).
- Backbone Conv2D 20, 36, 48, 56 → Dense 64, ReLU6, no batch norm.
- Widths scale by (classes/10)^0.45, hence the much larger 100-class model (101, 135, 157 filters for the last three layers).

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 10 | TQT logits 0710_1702 | 61.4 | 98.56 | 99.71 | 98.55 | 3301 |
| 10 | distilled softmax 0715_1818 | 61.7 | 98.05 | 99.43 | 98.04 | 3122 |
| 10 | TQT softmax 0703_1353 | 61.7 | 97.81 | 99.74 | 97.79 | 2776 |
| 100 | TQT softmax 0609_2036 | 427.3 | 96.33 | 99.24 | 96.31 | 895 |
| 100 | TQT logits 0710_1704 | 427 | 95.36 | 98.55 | 95.33 | 811 |

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | standard logits 0407_0725 | 61.2 | 97.31 | 3733 |
| 10 | Gray | QAT softmax 0407_1637 | 61.5 | 97.27 | 3708 |
| 10 | RGB | retrained | 61.8 | 99.29 | 3858 |
| 10 | RGB | distilled logits | 61.6 | 99.19 | 3865 |
| 10 | RGB | distilled | 61.8 | 99.12 | 3841 |
| 10 | RGB | distilled | 61.8 | 99.09 | 3856 |
| 10 | RGB | standard | 61.8 | 98.74 | 3578 |
| 10 | RGB | standard logits 0407_0932 | 61.6 | 97.43 | 3654 |
| 100 | Gray | standard logits 0407_1353 | 426.8 | 90.38 | 947 |
| 100 | Gray | QAT softmax 0406_1802 | 426.8 | 90.10 | 948 |
| 100 | RGB | standard logits 0407_1349 | 427.2 | 91.19 | 985 |
| 100 | RGB | standard | 427.4 | 90.61 | 986 |

### v24: v23 + adaptive contrast normalization

**Source:** [`models/digit_recognizer_v24.py`](../models/digit_recognizer_v24.py)

**Parameters:** RGB 50,863 (10 classes), 411,868 (100). Grayscale 50,863 (10), 411,868 (100).

- Luminance, then a custom layer: inverts the image if its mean is below 0.5 and stretches it to min–max. Same scaled backbone as v23, plus dropout 0.25.
- The normalization divides inside the graph (TFLite `DIV`).

The July 10-class uint8 export divides by zero on 620 of 111,646 images, hence the float32/uint8 gap. The file on Hugging Face keeps `DIV` in float and scores 99.23 %; `quantize_espdl.py` now does the same.

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 10 | TQT logits 0710_1850 | 68.7 | 99.25 | 99.74 | 98.73 | 2295 |
| 10 | distilled softmax 0714_2028 | 68.9 | 98.99 | 99.55 | 98.45 | 435 |
| 10 | TQT softmax 0607_1316 | 69 | 98.48 | 99.77 | 97.95 | 2825 |
| 100 | TQT logits 0710_1905 | 434.2 | 97.51 | 98.80 | 96.95 | 917 |
| 100 | TQT softmax 0709_1641 | 434.5 | 97.44 | 98.80 | 96.84 | 904 |

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | standard logits 0407_0823 | 65.1 | 97.79 | 3077 |
| 10 | Gray | QAT softmax 0407_1636 | 65.3 | 97.68 | 3074 |
| 10 | RGB | standard logits 0407_1031 | 67.7 | 98.21 | 3063 |
| 10 | RGB | standard | 68.0 | 97.85 | 3016 |
| 100 | Gray | standard logits 0407_1513 | 430.6 | 94.96 | 906 |
| 100 | Gray | QAT softmax 0406_1320 | 430.6 | 94.46 | 911 |
| 100 | RGB | standard logits 0407_1550 | 433.3 | 95.08 | 942 |
| 100 | RGB | standard | 433.6 | 93.87 | 943 |

### v27: soft preprocessing

**Source:** [`models/digit_recognizer_v27.py`](../models/digit_recognizer_v27.py)

**Parameters:** RGB 50,864 (10 classes), 411,869 (100). Grayscale 50,864 (10), 411,869 (100).

- Luminance → polarity inversion during training only (p = 0.5) → soft contrast (z-score + sigmoid) → learnable soft binarization (sharpness 10 for 10 classes, 5 for 100) → scaled v24-style backbone.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | standard logits 0407_0930 | 64.9 | 97.41 | 3027 |
| 10 | Gray | QAT softmax 0407_1637 | 65.2 | 96.97 | 3009 |
| 10 | RGB | standard | 67.8 | 97.38 | 2944 |
| 10 | RGB | standard logits 0407_1158 | 67.6 | 97.14 | 2934 |
| 100 | Gray | QAT softmax 0406_1802 | 430.5 | 92.39 | 926 |
| 100 | Gray | standard logits 0407_1717 | 430.5 | 92.12 | 907 |
| 100 | RGB | standard logits 0407_1752 | 433.2 | 92.69 | 937 |
| 100 | RGB | standard | 433.4 | 91.66 | 939 |

### v28: hard binarization

**Source:** [`models/digit_recognizer_v28.py`](../models/digit_recognizer_v28.py)

**Parameters:** RGB 50,862 (10 classes), 411,867 (100). Grayscale 50,862 (10), 411,867 (100).

- Threshold at the image mean with a straight-through estimator, then polarity normalization. Optional difference-of-Gaussians edge channel (`use_edge_fusion`, off by default).
- Scaled backbone.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | QAT softmax 0407_1637 | 64.6 | 97.15 | 3292 |
| 10 | Gray | standard logits 0407_1041 | 64.4 | 97.02 | 3281 |
| 10 | RGB | standard logits 0407_1314 | 67.0 | 97.25 | 3278 |
| 10 | RGB | standard | 67.2 | 96.90 | 3223 |
| 100 | Gray | standard logits 0407_1921 | 430 | 93.73 | 947 |
| 100 | Gray | QAT softmax 0406_1604 | 429.9 | 92.48 | 954 |
| 100 | RGB | standard logits 0407_2009 | 432.6 | 92.77 | 955 |
| 100 | RGB | standard | 432.8 | 92.42 | 952 |

### v29: binary + gradient channels

**Source:** [`models/digit_recognizer_v29.py`](../models/digit_recognizer_v29.py)

**Parameters:** RGB 51,042 (10 classes), 412,371 (100). Grayscale 51,042 (10), 412,371 (100).

- Two input channels for the CNN: the hard binary image and a sigmoid soft image, which keeps the information about wheel transitions.
- Scaled backbone.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | Gray | standard logits 0407_1142 | 69.1 | 97.84 | 2621 |
| 10 | Gray | QAT softmax 0407_1638 | 69.3 | 97.76 | 2611 |
| 10 | RGB | standard logits 0407_1425 | 71.3 | 97.83 | 2614 |
| 10 | RGB | standard | 71.6 | 97.66 | 2576 |
| 100 | Gray | standard logits 0407_2137 | 435 | 94.30 | 896 |
| 100 | Gray | QAT softmax 0406_1604 | 435 | 93.57 | 894 |
| 100 | RGB | standard logits 0407_2220 | 437.3 | 94.41 | 893 |
| 100 | RGB | standard | 437.5 | 93.87 | 870 |

### v32: distillation "super-teacher"

**Source:** [`models/digit_recognizer_v32_teacher.py`](../models/digit_recognizer_v32_teacher.py)

- PC only. MobileNetV2 style with optional squeeze-and-excitation (SE), 11 blocks, head 512 → 256. Width variants: small (0.75, no SE), medium, large (1.25), xl (1.5).
- Meant to be trained by ensemble distillation. Parameter counts were not rebuilt here.

The results below are the xl variant. It is not in `AVAILABLE_MODELS`.

July 2026 benchmark (RGB, TQT): no result.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | RGB | distilled | 2074.3 | 99.43 | 376 |
| 100 | RGB | distilled | 2110.5 | 96.37 | 358 |

### v33: ConvNeXt-Tiny super student (10 classes)

**Source:** [`models/digit_recognizer_v33_super_student_10.py`](../models/digit_recognizer_v33_super_student_10.py)

- PC only. Patch stem 4×4, stages of 3, 3, 9, 3 ConvNeXt blocks (96–768 channels), LayerNorm, GELU, DropPath. Estimated 10–15 M parameters in the file header (not rebuilt).
- Trained with `train_super_student.py`.

July 2026 benchmark (RGB, TQT): no result.

April 2026 benchmark: no result.

### v34: ConvNeXt-Small super student (100 classes)

**Source:** [`models/digit_recognizer_v34_super_student_100.py`](../models/digit_recognizer_v34_super_student_100.py)

- PC only. Stages of 3, 3, 27, 3 blocks (128–1024 channels). Estimated 30–50 M parameters in the file header (not rebuilt).

July 2026 benchmark (RGB, TQT): no result.

April 2026 benchmark: no result.

### v35: MobileNetV2 + squeeze-and-excitation

**Source:** [`models/digit_recognizer_v35.py`](../models/digit_recognizer_v35.py)

**Parameters:** RGB 248,532 (10 classes), 260,142 (100). Grayscale 248,172 (10), 259,782 (100).

- Conv2D(20) → 6 inverted residuals with SE (reduction 8): 28, 28, 48, 48, 64, 64 → head 128.

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 10 | TQT softmax 0703_1605 | 372.9 | 99.27 | 99.85 | 99.26 | 1139 |
| 100 | TQT logits 0710_1905 | 386.4 | 97.20 | 98.81 | 97.16 | 1299 |
| 100 | TQT softmax 0704_1544 | 386.6 | 96.10 | 98.53 | 95.99 | 1228 |

April 2026 benchmark: no result.

### v36: GhostNet + squeeze-and-excitation

**Source:** [`models/digit_recognizer_v36.py`](../models/digit_recognizer_v36.py)

**Parameters:** RGB 58,978 (10 classes), 69,868 (100). Grayscale 58,618 (10), 69,508 (100).

- Ghost blocks with SE: 32 (stride 2), 40, 56 (stride 2), 56, 72 → head 120.

July 2026 benchmark (RGB, TQT): no result.

April 2026 benchmark: no result.

### v37: wide teacher

**Source:** [`models/digit_recognizer_v37_teacher.py`](../models/digit_recognizer_v37_teacher.py)

**Parameters:** RGB 6,144,730 (10 classes), 6,190,900 (100). Grayscale 6,143,578 (10), 6,189,748 (100).

- PC only. Entry 64, 11 inverted residuals with SE (reduction 4) up to 192 channels, head 512, Dense 1024 → 512, dropout 0.4.

Best accuracy of the July benchmark in both tasks, but 6.6–6.8 MB.

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 10 | TQT softmax 0709_1625 | 6705 | 99.62 | 99.84 | 99.62 | 171 |
| 100 | TQT softmax 0709_1625 | 6752.4 | 97.98 | 99.16 | 97.94 | 184 |

April 2026 benchmark: no result.

December 2026: 97.85 % at 6705 KB (10 classes, one run). No 100-class run.

### v38: RepVGG style

**Source:** [`models/digit_recognizer_v38.py`](../models/digit_recognizer_v38.py)

**Parameters:** RGB 97,562 (10 classes), 106,292 (100). Grayscale 97,082 (10), 105,812 (100).

- Each block trains with 3×3, 1×1 and identity branches. Widths 24, 32, 32, 48, 48, 64 → 1×1 head 96.
- Every exporter folds the branches into single convolutions (`models/_reparam.py`), which leaves 86,730 parameters at 10 classes. The runs below were exported before this worked, with all their branches. The parameter counts above are for the multi-branch training form.

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 10 | TQT logits 0710_1645 | 121 | 99.13 | 99.80 | 99.11 | 1998 |
| 10 | TQT softmax 0707_1629 | 121.2 | 99.13 | 99.78 | 99.11 | 1801 |
| 100 | TQT logits 0710_1907 | 131.9 | 95.21 | 98.28 | 95.09 | 1791 |
| 100 | TQT softmax 0707_1641 | 132.1 | 94.06 | 97.54 | 93.89 | 1917 |

April 2026 benchmark: no result.

### v39: gated multi-scale depthwise fusion

**Source:** [`models/digit_recognizer_v39.py`](../models/digit_recognizer_v39.py)

**Parameters:** RGB 15,138 (10 classes), 19,548 (100). Grayscale 14,850 (10), 19,260 (100).

- Current source: stem 16 (stride 2), five blocks of 16, 16, 24, 40, 48 channels. Only the second block (spatial width ≥ 10) splits into gated 3×3 and 5×5 branches.

**The July results are for an earlier architecture**: the exports have 78,074 parameters (10 classes) and 86,804 (100), with split 3×3/5×5 branches in the first three blocks and no gate. The current source has not been benchmarked.

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 10 | TQT softmax 0707_1630 | 134.4 | 99.22 | 99.81 | 99.23 | 1657 |
| 10 | TQT logits 0710_1646 | 134.1 | 99.19 | 99.81 | 99.17 | 1813 |
| 100 | TQT logits 0710_1906 | 145 | 95.71 | 98.29 | 95.63 | 1688 |
| 100 | TQT softmax 0707_1841 | 145.3 | 94.81 | 97.69 | 94.63 | 1663 |

April 2026 benchmark: no result.

### v40: learnable soft binarization

**Source:** [`models/digit_recognizer_v40.py`](../models/digit_recognizer_v40.py)

**Parameters:** RGB 37,320 (10 classes), 41,730 (100). Grayscale 37,318 (10), 41,728 (100).

- Trainable luminance 1×1 conv → sigmoid binarization with learnable threshold and sharpness (1–15) → repeated to 3 channels → stem 8 → blocks 16, 16, 24, 32, 48 → 1×1 classifier.

The 10-class July exports match the current source. **The 100-class July exports do not**: they have 411,873 parameters and a scaled v24-style backbone (428 KB). The 10-class softmax export is published on Hugging Face.

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 10 | TQT logits 0711_1043 | 51.5 | 99.06 | 99.66 | 99.05 | 4385 |
| 10 | TQT softmax 0712_1723 | 50.4 | 99.06 | 99.66 | 99.03 | 5763 |
| 10 | distilled softmax 0714_1829 | 50.4 | 97.31 | 98.59 | 97.20 | 907 |
| 100 | TQT logits 0710_1905 | 428.1 | 95.49 | 98.71 | 95.14 | 938 |
| 100 | TQT softmax 0707_1841 | 428.4 | 95.30 | 98.60 | 94.94 | 850 |

April 2026 benchmark: no result.

### v41: two heads (tens + units)

**Source:** [`models/digit_recognizer_v41.py`](../models/digit_recognizer_v41.py)

**Parameters:** RGB 76,026 (10 classes), 81,924 (100). Grayscale 75,738 (10), 81,636 (100).

- v16 backbone, then two heads Dense(32) → ReLU6 → dropout 0.2 → softmax(10). Prediction = tens × 10 + units.
- Labels are split as `tens = digit // 10` and `units = digit % 10`. Outputs: `tens_probs` and `units_probs`, each [batch, 10].
- Settings in `config/models.py`: `V41_HEAD_DENSE_UNITS`, `V41_HEAD_DROPOUT`.
- With 10 classes it falls back to a plain single head (same as v16). Softmax only.

The uint8 export is broken (11.26 %). Float32 is 93.12 %. Commits of December 2026 add tests for the multi-head output mapping; the model has not been re-benchmarked.

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 100 | TQT softmax 0712_1434 | 137.4 | 93.12 | 97.03 | 11.26 | 566 |

April 2026 benchmark: no result.

### v42: soft-conditioned hierarchy

**Source:** [`models/digit_recognizer_v42.py`](../models/digit_recognizer_v42.py)

**Parameters:** RGB 76,026 (10 classes), 112,222 (100). Grayscale 75,738 (10), 111,934 (100).

- v16 backbone. Integer head (Dense 64 → 10) plus ten decimal heads (shared Dense 64, then Dense 32 → 10 each), combined by the integer probabilities.
- The `SoftConditioningCombine` layer computes `Σ P(integer=i) × P(decimal | integer=i)`, so all ten decimal heads receive gradients. QAT leaves this layer unchanged (`NoOpQuantizeConfig`).
- Outputs: `integer_probs` and `decimal_probs`, each [batch, 10].
- Settings in `config/models.py`: `V42_INTEGER_DENSE_UNITS`, `V42_SHARED_DECIMAL_DENSE_UNITS`, `V42_HEAD_DENSE_UNITS`, `V42_DROPOUT`, `V42_LOSS_WEIGHT_INTEGER`, `V42_LOSS_WEIGHT_DECIMAL`.
- Loss weights 0.7 integer, 0.3 decimal. With 10 classes it falls back to a single head. Softmax only.

The uint8 export is broken (7.01 %). Float32 is 94.20 %.

**July 2026 benchmark (RGB, TQT)**

| Classes | Run | Size KB | Float32 % | Real only % | uint8 % | Inf/s (PC) |
|---|---|---|---|---|---|---|
| 100 | TQT softmax 0712_1446 | 195.8 | 94.20 | 97.54 | 7.01 | 851 |

April 2026 benchmark: no result.

### v43: position-aware IoT model

**Source:** [`models/digit_recognizer_v43.py`](../models/digit_recognizer_v43.py)

**Parameters:** RGB, 10 classes: 80,786.

- Conv(16) → 6 inverted residuals (24, 24, 40, 40, 48, 48) → 1×1 Conv(96) → depthwise convolution over the whole 8×5 map → Dense.
- One weight per position instead of average pooling, because where the digit sits matters.

December 2026: 98.00 % at 137.5 KB (10 classes; 97.61 % on the larger test set that includes `public_meters`); 81.00 % exact at 148.4 KB (100 classes, mean of three runs, 89,516 parameters). The 100-class runs had more training data than those of the other models: see [the 100-class summary](#summary-december-2026-100-classes).

### v44: large 100-class model for a PC

**Source:** [`models/digit_recognizer_v44.py`](../models/digit_recognizer_v44.py)

- PC only. Residual stages of 64, 128 and 256 channels with squeeze-and-excitation and SiLU → 1×1 Conv(128) → Flatten → Dense(512).

No benchmark result.

### v45: v16 with a stretched grey input

**Source:** [`models/digit_recognizer_v45.py`](../models/digit_recognizer_v45.py)

- Luminance, then a per-image min-max stretch, then the v16 layers. The stretch has a `DIV`, which `quantize_espdl.py` keeps in float in the uint8 export.

No benchmark result.

### v46: universal inverted bottlenecks

**Source:** [`models/digit_recognizer_v46.py`](../models/digit_recognizer_v46.py)

**Parameters:** RGB, 10 classes: 55,282. 3.50 M multiply-accumulates, against 4.78 M for v16 and 4.42 M for v43.

- Stem 16 → one fused inverted bottleneck (24) → four inverted bottlenecks (24, 40, 40, 40; depthwise 3×3 and 5×5), as in MobileNetV4.
- Head of v43: one weight per position instead of average pooling.
- Same TFLite operators as v43. At 10 classes the uint8 and 8-bit ESP-DL files are each about 95 KB. None has run on a chip yet.

December 2026: 97.85 % at 94.9 KB (10 classes); 80.78 % exact at 105.8 KB (100 classes, mean of three runs, 64,012 parameters).

Before the full training, a comparison of the models with each other gave the figures below. They come from a short comparison on 2026-12-23: 10 epochs on 50,000 images, cross-entropy, 8,000 validation images, float models.

| Model | Seed 0 | Seed 1 | Mean % |
|---|---|---|---|
| v16 | 95.72 | 96.15 | 95.94 |
| v46 | 95.53 | 95.62 | 95.58 |
| v46 with training branches | 95.21 | 95.53 | 95.37 |
| v43 | 95.35 | 95.40 | 95.37 |
| v24 | 92.27 | 93.61 | 92.94 |

**An earlier v46** (commits `0606b679a` to `0d827b0c3`) had extra depthwise branches in training, folded at export. They did not help and were removed. Do not mix its runs with those of the current v46: their `model_summary.txt` lists `RepDepthwiseConv2D` layers, and their `.keras` files no longer load. In between, the current design was called v47.

### v48: position-aware teacher

**Source:** [`models/digit_recognizer_v48_teacher.py`](../models/digit_recognizer_v48_teacher.py)

**Parameters:** RGB 5,117,146 (10 classes), 5,163,316 (100). Grayscale 5,115,994 (10), 5,162,164 (100).

- PC only. The blocks of v37, with the feature map kept at 8×5 instead of 4×3.
- Head of v43: one weight per position instead of average pooling.

December 2026: 98.19 % at 5672.7 KB (10 classes, one run), against 97.85 % for v37 on the same pictures. No 100-class run. Whether it is a better teacher than v37 is not known.

### original_haverland: reference baseline

**Source:** [`models/original_haverland.py`](../models/original_haverland.py), [`models/cnn32.py`](../models/cnn32.py)

- Input batch norm → Conv 32, 64, 64 with batch norm, ReLU and max-pooling → Flatten → Dense(256) → softmax, dropout 0.2–0.4.
- Replica of `CNN_s2` from the haverland project. The model factory does not currently list it, so it was not rebuilt here.

**April 2026 benchmark**

| Classes | Input | Run | Size KB | Accuracy % | Inf/s (PC) |
|---|---|---|---|---|---|
| 10 | RGB | standard | 203.8 | 95.99 | 2892 |
| 100 | Gray | standard | 228.2 | 83.63 | 3103 |
| 100 | RGB | standard | 228.8 | 83.81 | 2698 |

## Rejected models

Kept in [`models/_tested_but_rejected/`](../models/_tested_but_rejected/). No current results.

| Group | Files |
|---|---|
| Early baselines | v1, v2, v5, minimal_cnn, simple_cnn, simple_cnn_v2, mnist_quantization, mobilenet_style, practical_tiny_depthwise |
| Larger or SOTA-block experiments | v8 (residual + SE), v9 (EfficientNet style), v10 (transformer style), v11 (GELU/Swish/SE/MBConv) |
| Residual and bottleneck trials | v12, v13, v14 |
| Positional-encoding trials | v20, v21, v22 |
| Transition-aware, 10 classes only | v25, v26 |
| Teacher and student pairs | v30 (EfficientNetB0 teacher), v31 (ResNet50 teacher) and their students |
| ESP-DL variants | esp_haverland_compatible, esp_high_capacity, esp_optimized_cnn, esp_quantization_ready (v1, v2, v2_aggressive, v3), esp_ultra_light |
| Validators (PC only) | deep_accuracy_validator, high_accuracy_validator, super_high_accuracy_validator |
| Haverland 100-class reference | dig_class100_s2 |

## Gaps

- No results found for v33, v34 or v36.
- v27, v28 and v29 have April results only.
- Current v39 (both tasks) has no results.
- v44 and v45 have no results.
- The grayscale columns of the [overview](#overview-accuracy-and-size-by-classes-and-colour) come from the February 2026 summary and are higher or lower than the April figures here.
