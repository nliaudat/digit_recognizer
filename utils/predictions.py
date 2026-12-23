"""Class scores of a model on known images: collect, score and save them.

train.py and bench_predict.py write the same .npz file:

    name, source, label   one entry per image
    scores_float          float model, one row per image, one column per class
    scores_uint8          quantized model, dequantized
    output                "softmax", "logits" or "unknown": what the scores are

Scores are the raw model output: probabilities for a softmax model, logits for a logits
model. A row of NaN means that the inference failed. A two-head model (v41, v42) has no
joint quantized scores, so its scores_uint8 row is 1 for the predicted class and 0 elsewhere.
"""
import os

import numpy as np

FAILED = -1


def predicted_classes(scores):
    """Best class of each row; FAILED where the inference failed."""
    scores = np.asarray(scores)
    failed = np.isnan(scores).any(axis=1)
    return np.where(failed, FAILED, np.argmax(np.where(np.isnan(scores), -np.inf, scores), axis=1))


def accuracy_summary(labels, predictions, nb_classes):
    """Exact and within-one-tenth accuracy, on integers. A failed inference is a wrong answer.

    Labels and predictions are class numbers. With 10 classes one step is a whole digit, so
    both figures are equal. The dial wraps: 9.9 and 0.0 are one tenth apart.
    """
    labels, predictions = np.asarray(labels, int), np.asarray(predictions, int)
    failed = predictions < 0
    tenths = (np.abs(labels - predictions) * (100 // nb_classes)) % 100
    tenths = np.minimum(tenths, 100 - tenths)
    n = len(labels)
    return {
        "images": n,
        "exact": float((~failed & (tenths == 0)).mean()) if n else 0.0,
        "within_tenth": float((~failed & (tenths <= 1)).mean()) if n else 0.0,
        "failed": int(failed.sum()),
    }


def keras_scores(model, x):
    """Scores of a Keras model; x is preprocessed for training."""
    outputs = model.predict(x, verbose=0)
    if isinstance(outputs, (list, tuple, dict)):
        from models import combine_multiheads
        outputs = combine_multiheads(outputs, model=model)
    return np.asarray(outputs, dtype=np.float32)


def tflite_scores(tflite_path, images):
    """Scores of a TFLite model; images are as loaded, uint8."""
    from benchmark.predictor import TFLiteDigitPredictor

    predictor = TFLiteDigitPredictor(tflite_path)
    run = predictor.predict_esp32 if predictor.is_quantized else predictor.predict
    rows = np.full((len(images), predictor.num_classes), np.nan, dtype=np.float32)
    for i, image in enumerate(images):
        prediction, _, _ = run(image)
        if prediction >= 0:
            rows[i] = predictor.last_scores
    return rows


def output_type(scores):
    """What the rows of scores are: "softmax", "logits", or "unknown" if every inference failed.

    Probabilities lie between 0 and 1 and each row sums to 1; logits can do the first
    without the second. The median row is used, because a uint8 softmax rounds its sums.
    """
    scores = np.asarray(scores)
    rows = scores[~np.isnan(scores).any(axis=1)]
    if not rows.size:
        return "unknown"
    in_range = rows.min() >= -0.01 and rows.max() <= 1.01
    sums_to_one = np.median(np.abs(rows.sum(axis=1) - 1.0)) <= 0.1
    return "softmax" if in_range and sums_to_one else "logits"


def save_predictions(path, names, sources, labels, scores_float=None, scores_uint8=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    scores = {"scores_float": scores_float, "scores_uint8": scores_uint8}
    known = scores_uint8 if scores_float is None else scores_float
    np.savez_compressed(
        path, name=np.asarray(names, dtype=str), source=np.asarray(sources, dtype=str),
        label=np.asarray(labels, dtype=np.int32), output=output_type(known),
        **{k: np.asarray(v, dtype=np.float32) for k, v in scores.items() if v is not None},
    )
