# Model files: which one to use

A training run with TQT (the default) writes to
`exported_models/<classes>cls_<colour>/<run name>/`. `<model>` below is the model
name, for example `digit_recognizer_v43`.

- `10cls_RGB`, `10cls_GRAY`: whole digits, 0-9.
- `100cls_RGB`, `100cls_GRAY`: digits with tenths, 0.0-9.9. Class `n` means `n / 10`.

## Download

The trained models are in [`exported_models/`](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models)
of this repository. Open the folder of your class count, then the folder of the run.
A run folder name ends with the date and time of the training, so it changes when a
model is trained again.

## For the ESP32 (TensorFlow Lite Micro)

**Use `full_models/tflite_micro/<model>_quantized_integer_quant_uint8.tflite`.**

- Input: one image, 32 x 20 pixels, `uint8` 0-255 (shape `1 x 32 x 20 x 3` for RGB).
- Output: `uint8` scores, one per class. The highest score is the digit. To turn a
  score into a probability, apply the output tensor's scale and zero point.
- Weights are INT8. A model with a `DIV` operation keeps that operation in float,
  so its op resolver must accept both types.
- One file serves every chip.

## Folders

| Folder in `full_models/` | Files | Use |
| --- | --- | --- |
| `tflite_micro/` | `*_quantized_integer_quant_uint8.tflite` | Firmware using TensorFlow Lite Micro |
| `esp32/`, `esp32s3/`, `esp32p4/` | `.espdl`, `.info`, `.json`, `.onnx`, chip `.tflite` files | Firmware using ESP-DL, one folder per chip |
| `pc/` | `<model>_float32.tflite` | Testing on a computer |
| `other/` | `float16`, `full_integer_quant` and other by-products | Not used |

`tflite_micro/`, `pc/` and the chip folders hold copies of files that are also at
the top of the run folder, where `bench_predict.py` and the other tools read them.

## The files of each chip folder

| File | Use |
| --- | --- |
| `<model>_<chip>.espdl` | The model ESP-DL loads. Keep the chip in line with your board. |
| `<model>_<chip>.info`, `.json` | Text description and quantization settings written with the `.espdl` |
| `<model>_<chip>_quantized.onnx` | The quantized graph, to regenerate the `.tflite` files |
| `<model>_<chip>_quantized_float32.tflite` | Float input and output, for testing on a computer |
| `<model>_<chip>_quantized_integer_quant_float32.tflite` | Intermediate of the export |

## Files at the top of the run folder

| File | Use |
| --- | --- |
| `best_model.keras` | Retraining, or converting again |
| `<model>.onnx` | Source of the ESP-DL export |

## Before you deploy

- Check the accuracy of the exact file you flash:
  `python bench_predict.py --new <run name> --classes 10 --color rgb`.
  It reads every data source, training images included, so it is higher than the
  held-out "Test accuracy" in `training_config.txt`.
- The `.espdl` accuracy is not measured by this benchmark.
- Colour models take **BGR** input: they are trained on images read with
  `cv2.imread`. The `meter_reader_tflite` component of `esphome_ai_component`
  does this with its default `input_order`; other firmware must do the same.
  `bench_predict.py` and `predict.py` feed BGR too.

## Older runs

Runs made before the folders existed can be sorted without retraining:

```powershell
$env:DIGIT_NB_CLASSES = '10'; $env:DIGIT_INPUT_CHANNELS = '3'
python -c "from quantize_espdl import organize_output_folder; organize_output_folder(r'exported_models\10cls_RGB\<run name>')"
```

This also deletes the old `*_integer_quant.tflite` and `*_full_integer_quant.tflite`
variants lying directly in `full_models/`, which the pipeline no longer uses.
