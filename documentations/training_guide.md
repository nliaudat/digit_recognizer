# Training and Fine-Tuning Guide

This guide covers the core training processes in the `digit_recognizer` project, including training from scratch, hyperparameter tuning, and fine-tuning existing models.

## 1. Top-Level Configurations (`config/`)
All scripts rely on the `config/` package for their global configuration (it replaced `parameters.py`). Before running any training workflow, ensure you have correctly set up:
- `MODEL_ARCHITECTURE`: Select the model you want to train (e.g., `"digit_recognizer_v12"`, `"cnn32"`).
- `BATCH_SIZE` & `EPOCHS`: Standard training loop parameters.
- `LEARNING_RATE` & `OPTIMIZER`: The default configurations for gradient descent.
- `DATA_SOURCES`: Paths to your datasets (augmented, real-world, etc.) and their respective weights in the pipeline.
- `QUANTIZE_MODEL`, `USE_QAT`, `ESP_DL_QUANTIZE`: The quantization flags for post-training quantization and quantization-aware training. Automatic overrides exist for certain architectures like `high_accuracy_validator`.

### Choosing the classes and colour
In order of priority:
1. `MANUAL_NB_CLASSES` and `MANUAL_INPUT_CHANNELS` in `config/__init__.py`, if set. They are `None` by default.
2. The command line: `--classes {10,100}` and `--color {rgb,gray}`.
3. The environment variables `DIGIT_NB_CLASSES` (10 or 100) and `DIGIT_INPUT_CHANNELS` (1 = grayscale, 3 = RGB). Scripts without the two options, such as `predict.py`, need these.

If nothing is set, the scripts print a warning and use **100 classes and RGB**. They never stop to ask.

`DATASET_CACHE_DIR` sets the folder of the image cache (default `.dataset_cache`).

### Loss and class weights
- **Intelligent focal loss** (`LOSS_TYPE = "IntelligentFocalLossController"`, used by the `adaptive` recipe): focuses more on difficult images as the accuracy passes the levels in `FOCAL_ACCURACY_THRESHOLDS`. `--no-focal-loss` turns it off.
- **Alpha** follows the number of classes, and difficult classes get more weight during training. `--no-dynamic-weights` turns the second part off.
- **Augmentation**: images augmented in advance, plus random changes to 30 % of the images in each epoch. See [Augmentation Strategy](augmentation_strategy.md).

The theory and settings are in [Advanced techniques](advanced-techniques.md).

## 2. Standard Training (`train.py`)
The `train.py` script is the central entry point for training a model from scratch.

### Basic Usage
To train one model:
```bash
python train.py --model digit_recognizer_v16 --classes 10 --color rgb
```
`--model` accepts the names in `AVAILABLE_MODELS` (`config/models.py`). Without it, `MODEL_ARCHITECTURE` is trained.

### Command-Line Arguments
You can override the `MODEL_ARCHITECTURE` dynamically using arguments, which allows you to run multiple instances concurrently in separate terminals without editing `config/models.py` each time.

- `--train [list of models]`: Train specific architectures sequentially or concurrently.
  ```bash
  python train.py --train digit_recognizer_v4
  python train.py --train cnn32 digit_recognizer_v12
  ```
- `--test_all_models`: Run a quick 1-epoch sanity check on every available architecture.
- `--train_all`: Train every architecture sequentially.
- `--use_tuner`: Run hyperparameter tuning before initiating the main training loop.
- `--debug`: Enable verbose TensorFlow logging and extra prints.
- `--no_cleanup`: Skip the automatic cleanup of checkpoint files post-training.
- `--seed N`: Seed for initial weights, batch order and augmentation. The images used and the train/validation/test split stay the same, so runs with different seeds can be compared.
- `--exclude-source NAME [NAME ...]`: Keep these data sources out of training, with every copy of their images in other folders. Mixup images are left out too. The model is then also scored on the excluded images, as a meter it has never seen.
  ```bash
  python train.py --model digit_recognizer_v16 --classes 10 --color rgb --seed 2
  python train.py --model digit_recognizer_v16 --classes 10 --color rgb --exclude-source GWF_watermeter
  ```

- `--recipe {onecycle,adaptive}`: Loss, learning-rate schedule and epoch limit together.
  - `onecycle`: cross-entropy, one learning-rate cycle, 60 epochs. **Default for 10 classes since 2026-12-25.** Same as `--no-focal-loss --no-dynamic-scheduler --lr-scheduler onecycle --epochs 60`.
  - `adaptive`: the settings of `config/`, with the focal loss controller, the dynamic scheduler and up to 250 epochs. Default for 100 classes, where `onecycle` has not been compared with it yet.

  Over 3 seeds, both gave the same 10-class accuracy within 0.2 points (v16, v40, v46). Single options such as `--epochs` or `--lr-scheduler` override the recipe.
- `--extra-source NAME [NAME ...]`: Choose the sets of off-centre and blurred training images: `static_augmentation_off-centre`, `static_augmentation_blur` or `none`. **Both are used by default**, with 10 classes since 2026-12-25 and with 100 since 2026-12-26. Validation and test images stay the same.

  With both, the 10-class v40 went from 76.5 to 82.4 % on UFPR-AMR when that set was left out of training (3 seeds). It did not improve on GWF (65.2 and 63.6 %). Both sets are in the repository. Generate them again after changing the labels or images of a real dataset:
  ```bash
  python datasets/tools/generate_offcentre_blur_datasets.py
  ```

With 100 classes, `dryad_wordwheel`, `scut_wmn` and `ufpr_amr` are used for training only (`train_only` in `config/data_sources.py`). Their tenths were predicted by the v37 model or read by eye, so scores on them would not be a true accuracy.

### Output
Models are heavily processed and exported to the `exported_models/` directory, saving:
- `best_model.keras`
- `<model>_quantized_integer_quant_uint8.tflite`
- `<model>_float32.tflite`
- With TQT, the ESP-DL files (see [Model files](model_files.md)).
- A visual training history plot.
- `training_log.csv`: one row per epoch, with the loss and learning-rate phase it was trained with (`focal_gamma`, `loss_phase`, `lr_phase`).
- `run.json`: seeds, code version, all settings, library versions, GPU, split sizes and hashes, best epoch, duration, and exact accuracy of the float and TFLite models. It is written at the start, so an interrupted run keeps its settings. `status` is `running`, `completed`, `failed` or `interrupted`.
- `predictions_val.npz`, `predictions_test.npz` and, with `--exclude-source`, `predictions_unseen.npz`: name, source, true label and every class score of each image (format in `utils/predictions.py`).

When a run completes, `train.py` deletes `training_state.json`, `training_state_optimizer.npy`, the `predictions_*.npz` files and the `tensorboard_logs/`, `assets/` and `variables/` folders, along with the checkpoints. Use `--no_cleanup` to keep them, for example to compare models image by image or to resume with the optimizer state. Failed and interrupted runs keep everything.

If the TFLite model cannot be evaluated, the run ends as `failed`, with its files kept, instead of recording an accuracy of 0.

## 3. Fine-Tuning Models (`fine-tune.py`)
If you have a pre-trained model and want to adapt it to new data (e.g., augmented datasets or correcting bad predictions) without starting from scratch, use `fine-tune.py`. By default, this script handles loading original datasets combined with heavily augmented data to avoid *catastrophic forgetting*.

### Usage
```bash
python fine-tune.py --model_path exported_models/<your_model_dir>/best_model.keras
```

### Command-Line Arguments
- `--strategy`: Strategy for fine-tuning (`full`, `last_layer`, `feature_extractor`).
- `--data_ratio`: Ratio of the original dataset to retain during training (default: 0.1).
- `--augmented_ratio`: Ratio of the augmented dataset to mix in (default: 0.9).
- `--learning_rate_multiplier`: Multiplier for `params.LEARNING_RATE` to ensure smaller weight updates (default: 0.5).

## 4. Retraining Specifically on Bad Predictions (`retrain.py`)
`retrain.py` is specifically built to adapt models to failed predictions dynamically. It differs from `fine-tune.py` by targeting a specific folder of difficult images and giving them a heavy weight multiplier in the data loader.

### Usage
```bash
python retrain.py --model_path exported_models/<your_model_dir>/best_model.keras --bad_images_dir datasets/real_integra_bad_predictions
```

### Key Differences
- Automatically appends the bad predictions folder to `params.DATA_SOURCES` if it isn't listed, or overrides its weight if it is.
- Implements a very low learning rate by default (`lr=0.0001`).
- Exports a new model labeled `_finetuned` using standard PTQ INT8 quantization.

## 5. Hyperparameter Tuning (`tuner.py`)
You can optimize the hyperparameters via KerasTuner. The module utilizes a "guaranteed unique" search strategy to iterate over different optimizers, learning rates, and batch sizes efficiently.

You can trigger this automatically from `train.py` using `--use_tuner` or it handles fallback execution manually within the codebase. The best parameters are summarized in a corresponding `best_hyperparameters.json` and a `.py` file for easy copying into `config/`.
