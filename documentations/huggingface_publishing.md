# Publishing the best models on Hugging Face

Study written 2026-12-22. Nothing has been uploaded yet.

## 1. Which models

Figures from `exported_models/*/test_results/model_comparison.csv` (July 2026 runs).
The accuracy column is **not a held-out score**, see section 2.

| Role | Folder under `exported_models/` | uint8 size | uint8 acc. |
|---|---|---|---|
| 10 classes, most accurate | `10cls_RGB/digit_recognizer_v16_10cls_RGB_TQT_LOGITS_0710_1848` | 127.7 KB | 0.9941 |
| 10 classes, best size/accuracy | `10cls_RGB/digit_recognizer_v40_10cls_RGB_TQT_SOFTMAX_0712_1723` | 50.4 KB | 0.9903 |
| 10 classes, author's pick | `10cls_RGB/digit_recognizer_v24_10cls_RGB_TQT_LOGITS_0710_1850` | 68.7 KB | 0.9873 |

The accuracy column is the benchmark's `Uint8_Accuracy` (uint8 model, ±1 pixel noise added).
Its `Float32_Accuracy` column is the same uint8 model with clean input.

**v24 uint8, fixed in the upload folder:** the exported file fails with a divide-by-zero (`DIV`
node) on 620 of 111,646 benchmark images, when the int8 divisor is stored as raw 0.
The folder's file was re-exported with `DIV` in float: no failures, 99.25% clean and
99.23% with noise, 66.8 KB. `quantize_espdl.py` now does the same for any model with a `DIV`.

Optional: `100cls_RGB` v24 LOGITS (`0710_1905`) scores 0.9695 at 434 KB.

Leave out:
- v3: fast, but not to be published (author's decision).
- v41 and v42: uint8 accuracy is 0.11 and 0.07, so the quantized export is broken.
- v37 teacher: 6.7 MB, not an ESP32 model.
- Distilled v16/v23/v24/v40: none is the best choice at its size.

## 2. Fix before quoting accuracy

- `benchmark/data.py` evaluates on every image of every data source, training images included.
- `utils/multi_source_loader.py` upsamples by weight (repeats with replacement) **before**
  `get_data_splits()` makes the train/test split. Copies of one image can land on both sides,
  so the "Test accuracy" in `training_config.txt` is optimistic too.
- Static augmentations of one source image can also straddle the split.

Best fix: set aside real images that no training run has seen (for example, newly captured
meter images) and score the four models on them. No retraining is needed if the images are new.
Otherwise, state in the model card that the figures include training data.

## 3. Licence and data

- The code is Apache-2.0. Apache-2.0 is the natural choice for the weights.
- Main real data source: `haverland/Tenth-of-step-of-a-meter-digit`. The repository now returns
  404 and its licence could not be read. Check any local copy you have for a licence file.
- Origin and licence of `real_integra` and `GWF_watermeter` are not recorded in the repo.
  Write down where they came from in the card.
- Publish weights only. Do not upload the datasets.

## 4. Repository layout

One model repository, one folder per model:

```
<hf-user>/digit-recognizer
├── README.md          # model card
├── config.json        # small index; also what the Hub counts as a download
├── 10cls/v16/  10cls/v24/  10cls/v40/
└── 100cls/v16/
```

Per model: `*_quantized_integer_quant_uint8.tflite`, `*_float32.tflite` (not the per-chip
`*_quantized_float32` ones), `full_models/*.espdl` (esp32, esp32s3, esp32p4), `<name>.onnx`,
`best_model.keras`. Leave out optimizer state, TensorBoard logs, `.info` dumps and `variables/`.

## 5. Model card draft (`README.md`)

```markdown
---
license: apache-2.0
pipeline_tag: image-classification
tags: [tflite, tflite-micro, esp-dl, esp32, onnx, keras, ocr, digit-recognition, water-meter, tinyml]
---
# Rotating meter digit recognition for ESP32

Small CNNs that read one rotating digit of a utility meter.
Code: https://github.com/nliaudat/digit_recognizer

## Input and output
- Input: one digit crop, BGR (the training order), 32 high x 20 wide, shape (1, 32, 20, 3).
- uint8 models: raw pixels 0-255. float32 models: pixels divided by 255.
- Output: 10 values (classes 0-9) or 100 values (0.0-9.9).
- LOGITS folders output raw scores (apply softmax for a confidence);
  SOFTMAX folders output probabilities. Dequantize with the tensor's scale and zero point.

## Models
(table from section 1, with the held-out accuracy and an output-type column)

## Training data
(sources, and where each came from)

## Limitations
Trained for meter digit crops, not handwriting or general OCR.
```

`library_name` is left out on purpose: the accepted value for this mix of formats was not checked.

## 6. Upload

```powershell
pip install -U huggingface_hub
```

```powershell
hf auth login
```

Build a clean staging folder outside the repo with the layout of section 4, then:

```powershell
hf repos create <hf-user>/digit-recognizer --private
```

```powershell
hf upload <hf-user>/digit-recognizer C:\temp\hf_digit_recognizer .
```

Check the rendered card and load one downloaded `.tflite`, then make the repository public in
its Settings page on huggingface.co.

## Sources

- https://huggingface.co/docs/hub/model-cards
- https://huggingface.co/docs/hub/models-download-stats
- https://huggingface.co/docs/huggingface_hub/guides/upload
- https://huggingface.co/docs/huggingface_hub/guides/cli
