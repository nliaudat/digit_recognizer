# Digit Recognizer

**Small neural networks that read the rotating digits of water, gas and electricity meters, made to run on an ESP32.**

![Water meter with a box, reading and confidence on each digit](documentations/images/water_meter_example.jpg)

You give a model the picture of one digit. It answers with the digit and a score for each possible answer. The models are small (50 to 140 KB) and work with TensorFlow Lite Micro and ESP-DL.

**[Download the trained models](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models)** · **[Read the documentation](documentations/readme.md)**

## Which model should I use?

| I want | Model | File size | Accuracy* |
|---|---|---|---|
| A good start: small and fast | [`10cls v40`](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v40_10cls_RGB_TQT_SOFTMAX_1225_2025) | 50 KB | 96.9% |
| The best accuracy | [`10cls v43`](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v43_10cls_RGB_TQT_SOFTMAX_1225_2022_2) | 137 KB | 98.0% |
| Nearly the best, at a smaller size | [`10cls v46`](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/10cls_RGB/digit_recognizer_v46_10cls_RGB_TQT_SOFTMAX_1225_2023) | 95 KB | 97.8% |
| Tenths too, when a digit is between two numbers (0.0 to 9.9) | [`100cls v46`](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models/100cls_RGB/digit_recognizer_v46_100cls_RGB_TQT_SOFTMAX_1225_2032) | 106 KB | 81.0% exact, 98.0% within 0.1 |

\* Measured on a PC on pictures kept out of training, but from the same collection of meters. **Expect less on a meter the model has never seen.**

All files are in [`exported_models/`](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models), one folder per training run. All models and results are in the [model reference](documentations/models_reference.md).

## Try it on your computer

You need Python 3.12 and a picture of a single digit, cropped like the boxes above.

1. Install the packages:

   ```bash
   pip install tensorflow==2.20.0 opencv-python==4.10.0.84 numpy==1.26.4
   ```

2. Download the [v40 model file](https://github.com/nliaudat/digit_recognizer/raw/main/exported_models/10cls_RGB/digit_recognizer_v40_10cls_RGB_TQT_SOFTMAX_1225_2025/digit_recognizer_v40_quantized_integer_quant_uint8.tflite) into the same folder as your picture.

3. Save this as `read_digit.py` and run `python read_digit.py`:

   ```python
   import cv2
   import numpy as np
   import tensorflow as tf

   model = tf.lite.Interpreter("digit_recognizer_v40_quantized_integer_quant_uint8.tflite")
   model.allocate_tensors()
   inp, out = model.get_input_details()[0], model.get_output_details()[0]

   image = cv2.imread("digit.jpg")          # your picture; keep OpenCV's BGR colours
   image = cv2.resize(image, (20, 32))      # 20 wide, 32 high
   model.set_tensor(inp["index"], image[np.newaxis].astype(np.uint8))
   model.invoke()
   print("Digit:", np.argmax(model.get_tensor(out["index"])))
   ```

## Put it on an ESP32

| Your firmware uses | File to take |
|---|---|
| TensorFlow Lite Micro | the one ending in `_quantized_integer_quant_uint8.tflite` |
| ESP-DL on an ESP32-S3 or ESP32-P4 | the one ending in `_esp32s3.espdl` or `_esp32p4.espdl` |

- **With ESPHome**, use [esphome_ai_component](https://github.com/nliaudat/esphome_ai_component), which reads meters with these models.
- **With your own firmware**, send a 20 × 32 pixel image, colours in **BGR** order, values 0 to 255 for the TensorFlow Lite Micro file.

More in [Model files](documentations/model_files.md).

## Train your own

```bash
git clone https://github.com/nliaudat/digit_recognizer.git
cd digit_recognizer
pip install -r requirements_py3.12.3.txt
python train.py --model digit_recognizer_v40 --classes 10 --color rgb
```

A training takes several hours. The model and its ESP32 files are then in a new folder in `exported_models/10cls_RGB/`.

See the [training guide](documentations/training_guide.md) for the options and your own images.

## Documentation

| I want to | Read |
|---|---|
| Compare the models | [Model reference](documentations/models_reference.md) |
| Know which file goes on which chip | [Model files](documentations/model_files.md) |
| Train or fine-tune a model | [Training guide](documentations/training_guide.md) |
| Make a model smaller for a chip | [Quantization guide](documentations/TFLite_Quantization_Guide.md) |
| Measure models | [Benchmarking and prediction](documentations/benchmarking_and_prediction.md) |
| Find out why a model is wrong | [Analysis and debugging](documentations/analysis_and_debugging.md) |

The [full list](documentations/readme.md) also covers augmentation, distillation and the design decisions.

## Contributing

Ideas, bug reports and pull requests are welcome: [open an issue](https://github.com/nliaudat/digit_recognizer/issues).

## Credits and license

The first images came from haverland's *Tenth-of-step-of-a-meter-digit* project, which is no longer online. The real images used here are published as [digit-meter-dataset](https://huggingface.co/datasets/nliaudat/digit-meter-dataset).

Licensed under Apache-2.0.
