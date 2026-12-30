# Documentation

Start with the [main readme](../readme.md) for a first prediction.

## Use a model
- [Download the trained models](https://github.com/nliaudat/digit_recognizer/tree/main/exported_models)
- [Model reference](models_reference.md): every model, its results, and which one to choose. Also RGB against grayscale.
- [Model files](model_files.md): which exported file goes on which chip.
- [Hugging Face](huggingface_publishing.md): the July 2026 models and the dataset published there.

## Train and export
- [Training guide](training_guide.md): settings, training, fine-tuning, retraining on bad predictions, tuning.
- [Quantization guide](TFLite_Quantization_Guide.md): TQT, QAT and PTQ, uint8 against int8, settings per chip.
- [ESP-DL export](espdl.md): making `.espdl` files, which file for which chip, limits.
- [Augmentation strategy](augmentation_strategy.md): how the training images are varied.
- [Knowledge distillation](distillation.md): training a small model with a larger one.

## Measure and debug
- [Benchmarking and prediction](benchmarking_and_prediction.md): `predict.py`, `bench_predict.py`, charts.
- [Analysis and debugging](analysis_and_debugging.md): quantization errors, dataset balance, model internals.

## Background
- [Advanced techniques](advanced-techniques.md): focal loss, class weights and quantization in depth.
- [Novel practices](novel_practices.md): the ideas tried in this project.
- Design decisions: [TQT over QAT](adr/ADR-001-tqt-over-qat.md), [GhostNet for IoT](adr/ADR-002-ghostnet-for-iot.md), [grayscale over RGB](adr/ADR-003-grayscale-over-rgb.md), [RMSprop for 100 classes](adr/ADR-004-rmsprop-for-100-class.md), [static augmentation](adr/ADR-005-static-augmentation.md), [10 classes first](adr/ADR-006-10-classes-primary.md).
