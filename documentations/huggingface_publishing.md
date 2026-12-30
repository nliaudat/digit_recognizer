# Published models on Hugging Face

Published 2026-12-22, public: https://huggingface.co/nliaudat/digit-recognizer

The model card on the Hub describes the files there. This file records the choices behind it.

**The current models are downloaded from [`exported_models/`](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models)
on GitHub, not from the Hub.** The Hub still holds the July 2026 runs. Their folders are no
longer in `exported_models/`; they remain in the git history. Sections 1 and 2 describe those runs.

## 1. Which models

| Folder on the Hub | Source folder under `exported_models/` | uint8 size | Clean | ±1 noise |
|---|---|---|---|---|
| `10cls/v16` | `10cls_RGB/digit_recognizer_v16_10cls_RGB_TQT_LOGITS_0710_1848` | 127.7 KB | 99.42% | 99.41% |
| `10cls/v24` | `10cls_RGB/digit_recognizer_v24_10cls_RGB_TQT_LOGITS_0710_1850` | 66.8 KB | 99.25% | 99.23% |
| `10cls/v40` | `10cls_RGB/digit_recognizer_v40_10cls_RGB_TQT_SOFTMAX_0712_1723` | 50.4 KB | 99.06% | 99.03% |
| `100cls/v16` | `100cls_RGB/digit_recognizer_v16_100cls_RGB_TQT_LOGITS_0710_1907` | 138.6 KB | 96.14% | 96.05% |

Both accuracy columns are the uint8 model on the benchmark's full image set (the benchmark's
`Float32_Accuracy` and `Uint8_Accuracy` columns). They are **not held-out scores**, see section 2.

**v24 uint8:** the published file differs from the one in `exported_models/`. The original failed
with a divide-by-zero (`DIV` node) on 620 of 111,646 images, when the int8 divisor was stored as
raw 0. The published file keeps `DIV` in float. `quantize_espdl.py` now does the same for any
model with a `DIV`.

Optional: `100cls_RGB` v24 LOGITS (`0710_1905`) scores 0.9695 at 434 KB.

Leave out:
- v3: fast, but not to be published (author's decision).
- v41 and v42: uint8 accuracy is 0.11 and 0.07, so the quantized export is broken.
- v37 teacher: 6.7 MB, not an ESP32 model.
- Distilled v16/v23/v24/v40: none is the best choice at its size.

## 2. Accuracy of the July runs is not held-out

The model card says so. Runs made since December 2026 use a split that keeps each original
image on one side (`utils/grouped_split.py`). The reasons for the July runs:

- `benchmark/data.py` evaluates on every image of every data source, training images included.
- `utils/multi_source_loader.py` upsamples by weight (repeats with replacement) **before**
  `get_data_splits()` makes the train/test split. Copies of one image can land on both sides,
  so the "Test accuracy" in `training_config.txt` is optimistic too.
- Static augmentations of one source image can also straddle the split.

Best fix: set aside real images that no training run has seen (for example, newly captured
meter images) and score the four models on them. No retraining is needed if the images are new.
Then replace the figures on the card.

## 3. Licence and data

- The model card on the Hub declares the current files for non-commercial research use only; earlier
  revisions were published under Apache-2.0 (checked 2026-12-30).
- `haverland/Tenth-of-step-of-a-meter-digit`, the main real data source, was Apache-2.0
  ([archived repository](https://web.archive.org/web/20260418144420/https://github.com/haverland/Tenth-of-step-of-a-meter-digit);
  the original is offline).
- `real_integra` and `GWF_watermeter` are the author's own data.
- The licences of all sources are in [datasets/LICENSES.md](../datasets/LICENSES.md).
- The dataset is published too, see section 6.

## 4. Not tested

No file was tested on an ESP32. The ESP-DL files were not run at all.

## 5. Updating the repository

The upload folder is `D:\hf_digit_recognizer`, outside this git repository. Each model folder
holds the uint8 and float32 TFLite files, three `.espdl` files, ONNX and Keras. After changing
it (the `hf` login must have write access):

```powershell
hf upload nliaudat/digit-recognizer D:\hf_digit_recognizer .
```

`hf upload` adds and overwrites files. It does not remove files deleted locally.

## 6. Dataset

Published 2026-12-22, public: https://huggingface.co/datasets/nliaudat/digit-meter-dataset

- The six real sources, 32,573 files (32,149 distinct images), one Parquet file per source.
  Augmented and mixup images are left out.
- All six were included, author's decision, haverland images and copies of them among them.
- The card declares the licence `other` (mixed), updated 2026-12-30: Apache-2.0 for the haverland
  images, CC BY 4.0 for the author's own images (credit `nliaudat`).
- **Open:** one picture is labelled 8.6 in `real_integra` and 4.0 in
  `real_integra_bad_predictions` (it shows a 4). Some files have no label.

The upload folder is `D:\hf_digit_dataset`. It was built from `datasets/` and checked against it,
image by image and label by label.

## Sources

- https://huggingface.co/docs/hub/model-cards
- https://huggingface.co/docs/hub/models-download-stats
- https://huggingface.co/docs/huggingface_hub/guides/upload
- https://huggingface.co/docs/huggingface_hub/guides/cli
