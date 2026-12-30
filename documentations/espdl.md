# ESP-DL export

How the `.espdl` files are made, and which one goes on which chip. ESP-DL is
Espressif's inference library; [esp-ppq](https://github.com/espressif/esp-ppq)
quantizes the model for it. For TensorFlow Lite Micro files, see
[Model files](model_files.md).

## Versions

| Package | Version |
|---|---|
| `esp-ppq` | 1.3.18 |
| `onnx` | 1.19.1 |
| `onnxsim` | 0.8.1 |
| ESP-DL (in the firmware) | 3.3.18 |

The Python versions are pinned in
[`requirements_py3.12.3.txt`](../requirements_py3.12.3.txt) and
[`docker/requirements.txt`](../docker/requirements.txt).

## Export while training

```bash
python train.py --model digit_recognizer_v43 --classes 10 --color rgb
```

With `QUANTIZATION_MODE = "tqt"` in [`config/quantization.py`](../config/quantization.py),
training ends with the ESP-DL export. These settings in the same file control it:

| Setting | Value | Meaning |
|---|---|---|
| `TQT_EXPORT_ALL_TARGETS` | `True` | Export every chip of `TQT_ALL_TARGETS`, not only `TQT_TARGET` |
| `TQT_ALL_TARGETS` | `esp32`, `esp32s3`, `esp32p4` | Remove the chips you do not use to save time |
| `TQT_NUM_BITS` | 8 | Quantization width |
| `TQT_TIMEOUT_S` | 3600 | Time limit of one export |

## Export a trained model

Run this from the repository root. It needs the training datasets, which are used
for calibration.

```bash
python quantize_espdl.py --model digit_recognizer_v43 --keras path/to/best_model.keras --output path/to/folder --target esp32s3 --classes 10 --color rgb --tflite
```

`--target` is `esp32`, `esp32s3` or `esp32p4`. `--classes` and `--color` must match
the training. Without `--tflite`, the TFLite files are not written.

The files are sorted into `full_models/<chip>/` in the output folder. See
[Model files](model_files.md).

## Which file for which chip

The order of the weights depends on the chip, so there are three formats.

| Chip | File | esp-ppq target |
|---|---|---|
| ESP32, S2, C2, C3, C5, C6 | `<model>_esp32.espdl` | `c` |
| ESP32-S3 | `<model>_esp32s3.espdl` | `esp32s3` |
| ESP32-P4, S31 | `<model>_esp32p4.espdl` | `esp32p4` |

- The C3 and the other chips of the first row need no export of their own: use
  the `_esp32` file. `quantize_espdl.py` does not accept `--target esp32c3`.
- ESP-DL 3.3.18 does not list the H4, C4 or C61 as targets.
- ESP-DL needs ESP-IDF 5.4 or newer, and 6.0 or newer for the C5 and S31.
- A file in the wrong format gives wrong results without an error from ESP-DL.

## Use it with ESPHome

[esphome_ai_component](https://github.com/nliaudat/esphome_ai_component) reads
meters with these files. Its ESP-DL support is alpha: see its documentation for
the configuration.

## Limits

- **v24 does not work with that component**, and exporting it again does not help.
  The component needs an int8 or int16 input with the channels last. Files made
  with `esp-ppq` 1.2.11 have a float input. `esp-ppq` 1.3.18 gives an int8 input, but
  its shape is `1 x 3 x 32 x 20` (channels first), which the component refuses.
- **Exporting v24 for other firmware:** `--keras` fails, because Keras does not load
  the `Lambda` layer in its `best_model.keras`. Start from the ONNX file of the run:
  replace `--keras ...` with `--onnx path/to/digit_recognizer_v24.onnx --skip_onnx_export`.
- **Accuracy:** `bench_predict.py` does not measure `.espdl` files. Check the
  readings on your board.
- **Boards:** the list of chips above comes from the libraries. It is not a list
  of tested boards.
- **Memory:** on an ESP32-S3, v43 used about 176 KB of heap with ESP-DL, against
  a 64 KB tensor arena with TensorFlow Lite Micro. This was measured with an
  earlier version of the component's runtime. Chips with little RAM may not have
  enough.
- **Old files:** `_esp32.espdl` files made before 2026-12-23 are float models.
  Export them again.

## Problems

| Message | Cause and fix |
|---|---|
| `No module named 'onnx.mapping'` | `onnx` 1.19 with an older copy of the export script. Update the script. |
| `No ESP-DL quantization for 'esp32c3'` | Use `--target esp32`. |
| `TQT may have issues with ops: {'Reshape'}` | A warning. The export continues. |
