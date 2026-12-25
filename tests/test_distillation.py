"""Regression tests: what the student is trained towards, and how it is judged."""

import json

import numpy as np
import pytest
import tensorflow as tf

import config as params
import utils.train_distill_helper as helper
from models.model_factory import create_model_by_name
from utils.distiller import (
    AdaptiveEnsembleDistiller, Distiller, DistillationProgressCallback, EnsembleDistiller,
    MixedInputDistiller, ProgressiveDistiller,
)
from utils.ensemble_teacher import AdaptiveEnsembleTeacher

RNG = np.random.default_rng(0)
X = RNG.random((130, 4)).astype("float32")


def _net(activation, seed, scale=1.0):
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(10, activation=activation)])
    model.set_weights([w * scale for w in model.get_weights()])
    return model


def _logits_and_softmax(seed, scale=20.0):
    """The same network twice, with and without its softmax."""
    logits, probs = _net(None, seed, scale), _net("softmax", seed)
    probs.set_weights(logits.get_weights())
    return logits, probs


def _ensemble(students=1):
    teachers = [_logits_and_softmax(s)[1] for s in (1, 2)]
    return AdaptiveEnsembleTeacher(teachers, [0.99, 0.98], temperature=4.0)


@pytest.mark.parametrize("make", [
    lambda s, t: Distiller(s, t),
    lambda s, t: ProgressiveDistiller(s, t),
    lambda s, t: EnsembleDistiller(s, [t, t]),
    lambda s, t: MixedInputDistiller(s, t, teacher_input_fn=lambda x: x),
    lambda s, t: AdaptiveEnsembleDistiller(s, _ensemble()),
])
def test_validation_accuracy_covers_every_batch(make):
    student = _net("softmax", 0)
    y = student.predict(X, verbose=0).argmax(1).astype("int32")
    y[:128] = (y[:128] + 1) % 10          # right only on the last batch, of 2 images
    distiller = make(student, _net("softmax", 1))
    distiller.compile(tf.keras.optimizers.SGD(0.0), metrics=["accuracy"])
    history = distiller.fit(X, y, validation_data=(X, y), batch_size=64, epochs=1, verbose=0).history
    assert history["val_accuracy"][0] == pytest.approx(2 / 130, abs=1e-6)
    assert {"val_loss", "val_student_loss", "val_distill_loss"} <= set(history)


@pytest.mark.parametrize("teacher_logits", [True, False])
@pytest.mark.parametrize("student_logits", [True, False])
def test_loss_is_zero_only_when_the_student_equals_the_teacher(teacher_logits, student_logits):
    same = _logits_and_softmax(3, scale=5.0)
    other = _logits_and_softmax(4, scale=5.0)
    teacher = same[0 if teacher_logits else 1]
    for pair, expected in ((same, 0.0), (other, None)):
        student = pair[0 if student_logits else 1]
        distiller = Distiller(student, teacher, temperature=4.0, mode="soft")
        distiller.compile("sgd")
        loss = float(distiller._distillation_loss(X, student(X)))
        assert loss == pytest.approx(0.0, abs=1e-4) if expected == 0.0 else loss > 0.05


def test_ensemble_teaches_the_student_to_be_as_sure_as_the_teachers():
    logits, probs = _logits_and_softmax(1)
    teacher = AdaptiveEnsembleTeacher([probs, probs], [0.99, 0.99], temperature=4.0)
    distiller = AdaptiveEnsembleDistiller(logits, teacher)
    distiller.compile("sgd")
    sure = float(distiller._distillation_loss(X, logits(X)))
    unsure = float(distiller._distillation_loss(X, logits(X) / 4.0))
    assert sure == pytest.approx(0.0, abs=1e-3)
    assert unsure > 0.1


def test_soft_gradients_keep_their_size_at_high_temperature():
    logits = tf.Variable(RNG.normal(size=(64, 10)).astype("float32") * 0.1)
    teacher = tf.nn.softmax(RNG.normal(size=(64, 10)).astype("float32") * 0.1)
    sizes = []
    for temperature in (4.0, 8.0):
        distiller = Distiller(_net(None, 0), _net("softmax", 1), temperature=temperature, mode="soft")
        distiller.compile("sgd")
        with tf.GradientTape() as tape:
            loss = distiller._compute_distillation_loss(teacher, logits, temperature)
        sizes.append(float(tf.norm(tape.gradient(loss, logits))))
    assert sizes[1] == pytest.approx(sizes[0], rel=0.05)


def test_progressive_schedule_reaches_the_compiled_step():
    distiller = ProgressiveDistiller(_net("softmax", 0), _net("softmax", 1), initial_temperature=8.0,
                                     final_temperature=2.0, initial_alpha=0.0, final_alpha=1.0, total_epochs=3)
    distiller.compile(tf.keras.optimizers.SGD(0.0))
    y = RNG.integers(0, 10, 128).astype("int32")
    h = distiller.fit(X[:128], y, epochs=3, batch_size=128, verbose=0,
                      callbacks=[DistillationProgressCallback()]).history
    # The weights never change, so only the schedule can move the loss
    assert h["loss"][0] == pytest.approx(h["distill_loss"][0], rel=1e-4)     # alpha 0
    assert h["loss"][2] == pytest.approx(h["student_loss"][2], rel=1e-4)     # alpha 1
    assert distiller.temperature == pytest.approx(2.0)


def test_adaptive_ensemble_trains():
    student = _net("softmax", 0)
    distiller = AdaptiveEnsembleDistiller(student, _ensemble(), alpha=0.0)
    distiller.set_total_epochs(5)
    distiller.compile(tf.keras.optimizers.Adam(0.05), metrics=["accuracy"])
    y = np.zeros(130, "int32")
    h = distiller.fit(X, y, epochs=5, verbose=0, callbacks=[DistillationProgressCallback()]).history
    assert h["distill_loss"][-1] < h["distill_loss"][0]


def test_failed_deployment_export_fails_the_distillation(tmp_path, monkeypatch):
    for name, value in {"NB_CLASSES": 10, "INPUT_CHANNELS": 3, "TQT_EXPORT_ALL_TARGETS": False}.items():
        monkeypatch.setattr(params, name, value)
    shape = (params.INPUT_HEIGHT, params.INPUT_WIDTH, 3)
    model = create_model_by_name("digit_recognizer_v3", num_classes=10, input_shape=shape)
    x = RNG.random((64, *shape)).astype("float32")
    y = model.predict(x, verbose=0).argmax(1)    # the teacher has to pass its sanity check
    checkpoint = tmp_path / "teacher.keras"
    model.save(checkpoint)

    def quantize_fails(cmd, *args, **kwargs):
        raise helper.subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(helper, "load_distillation_data", lambda **k: (x, y, x, y, x, y))
    monkeypatch.setattr(helper, "load_teacher_from_checkpoint", lambda **k: model)
    monkeypatch.setattr(helper, "train_student_distillation",
                        lambda **k: (Distiller(model, model), None))
    monkeypatch.setattr(helper, "export_keras_to_onnx", lambda *a, **k: True)
    monkeypatch.setattr(helper, "validate_model_for_tqt", lambda path: True)
    monkeypatch.setattr(helper.subprocess, "run", quantize_fails)

    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="export failed with exit code 1"):
        helper.run_distillation_pipeline(
            teacher_types=["v3"], teacher_checkpoints=[str(checkpoint)], student_variant="digit_recognizer_v3",
            num_classes=10, color_mode="rgb", output_dir=str(out), use_tqt=True)
    assert (out / "best_model.keras").exists()
    saved = json.loads((out / "training_config.json").read_text(encoding="utf-8"))
    assert len(saved["export_errors"]) == 1
