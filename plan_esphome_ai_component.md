# Plan: replace the outdated digit models in esphome_ai_component

Status: proposal, nothing in `esphome_ai_component` has been changed.
Paths marked *consumer* are relative to `esphome_ai_component`, the others to `digit_recognizer`.

## Why

`config_coldwater.yaml` runs `models/digit_recognizer_v24_quantized_integer_quant_uint8.tflite`, an export of the
7 June training. It divides in integer arithmetic. On some ordinary images the divisor is stored as 0, and the
inference stops with a "divide by zero" error. `config.yaml` and `config_analog_gauge_reader_test.yaml` use the same file.

All files were scored on a PC with the same 9,820 held-out images:

| uint8 model | Accuracy | Failed inferences | Digits with confidence >= 0.90 | Wrong, but >= 0.90 |
|---|---|---|---|---|
| v24 in the consumer now | 92.57% | **84** | 85.7% | 1.02% |
| v40 in the consumer now | 91.09% | 0 | 82.3% | 1.68% |
| v24 of 23 December | 96.77% | 0 | 92.1% | 0.78% |
| v40 of 23 December | 96.44% | 0 | 90.0% | 0.59% |
| v43 of 23 December | 97.32% | 0 | 94.4% | 0.74% |

The confidence column matters because `config_coldwater.yaml` rejects a reading if any digit is below 0.90.

## Step 1: replace the model files

Keep the same names, so no YAML path changes.

| Copy from `exported_models/10cls_RGB/` | To (*consumer*) | New SHA-1 |
|---|---|---|
| `digit_recognizer_v24_10cls_RGB_TQT_SOFTMAX_1223_1622/digit_recognizer_v24_quantized_integer_quant_uint8.tflite` | `models/` | `fb6fa1bd0ef5d7df8a2790b014ee0777473f9b39` |
| `digit_recognizer_v40_10cls_RGB_TQT_SOFTMAX_1223_1623/digit_recognizer_v40_quantized_integer_quant_uint8.tflite` | `models/` | `271964ce259a1b0e13ee8f63a909e22959263bf4` |

The present files have SHA-1 `94768d5c...` (v24) and `2322076d...` (v40).

v24 is the smaller change because it is the model in use. v40 is 27% smaller (51.6 kB against 70.6 kB), and the notes in
`config_coldwater.yaml` give 990 ms per inference for the old v40 against 2600 ms for the old v24.
v43 is the most accurate, but it is twice the size of v24 (140.8 kB) and has never been in the consumer. Treat it as a separate trial.

## Step 2: refresh what describes the models

- Regenerate `models/digit_recognizer_v24_*.txt` and `models/digit_recognizer_v40_*.txt` with
  `tools/check_tflite_model.py`; they describe the old files.
- In `config_coldwater.yaml`, the comments "98.86% acc" (v24) and "99.06 acc" (v40) belong to older exports. Replace them with
  the figures above, and measure the inference time and memory again on the device.

## Step 3: test on the ESP32 before relying on it

The new files have only been run on a PC.

1. Build `config_coldwater.yaml`. The tensor arena is estimated from the model file at build time, so a
   changed size needs no edit. Read the estimate in the build output.
2. Check in the log that the model loads, that no operator is missing and that the arena is large enough. The new v24 keeps its division
   in float, so it uses conversion steps (`DEQUANTIZE`, `QUANTIZE`) around it. `DEQUANTIZE` is in the consumer's operator list.
3. Compare at least 20 readings with the real meter, including dark and low-contrast images.
4. Check the inference time and the per-digit confidences.

No firmware code change is needed for the output: these are softmax models, which the automatic detection handles.

## Step 4: publish

Several test configurations download v24 from the `main` branch on GitHub (for example `tests/components/tflite_camera/common.yaml`),
so they keep the old file until the change is on `main`.

## Going back

Restore the two old files with git, then rebuild:

```powershell
git checkout HEAD -- models/digit_recognizer_v24_quantized_integer_quant_uint8.tflite models/digit_recognizer_v40_quantized_integer_quant_uint8.tflite
```

Once the replacement is committed, use the commit before it instead of `HEAD`.
