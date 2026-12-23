"""Fusing training branches must not change what a model computes."""

import numpy as np
import pytest
import tensorflow as tf

import config as params
from models._reparam import deploy_model
from models.digit_recognizer_v38 import RepVGGBlock, create_digit_recognizer_v38
from models.digit_recognizer_v46 import create_digit_recognizer_v46
from utils.train_modelmanager import TFLiteModelManager

RNG = np.random.default_rng(0)


def _randomize_batchnorm(model):
    """As after a training: a fresh batch norm would hide most fusion mistakes."""
    for layer in model._flatten_layers():
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            n = layer.gamma.shape
            layer.set_weights([RNG.uniform(0.5, 1.5, n), RNG.normal(0, 0.3, n),
                               RNG.normal(0, 0.3, n), RNG.uniform(0.5, 1.5, n)])
    return model


def test_fused_model_gives_the_same_output_after_a_reload(tmp_path):
    model = _randomize_batchnorm(create_digit_recognizer_v38())
    model.save(tmp_path / "m.keras")
    fused = deploy_model(tf.keras.models.load_model(tmp_path / "m.keras", compile=False))
    x = RNG.random((8,) + tuple(params.INPUT_SHAPE)).astype("float32")

    np.testing.assert_allclose(fused.predict(x, verbose=0), model.predict(x, verbose=0), atol=1e-5)
    assert fused.count_params() < model.count_params()
    assert deploy_model(fused) is fused


@pytest.mark.parametrize("size", [(16, 10), (15, 9), (16, 9)])
@pytest.mark.parametrize("channels", [6, 8])       # 6 to 6 has an identity branch when the stride is 1
@pytest.mark.parametrize("stride", [1, 2])
def test_fusion_at_every_size_and_stride(size, channels, stride):
    inputs = tf.keras.Input(size + (6,))
    model = _randomize_batchnorm(tf.keras.Model(inputs, RepVGGBlock(6, channels, stride)(inputs)))
    x = RNG.random((4,) + size + (6,)).astype("float32")
    np.testing.assert_allclose(deploy_model(model)(x), model(x), atol=1e-5)


def test_a_model_without_branches_is_left_alone():
    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(2)])
    assert deploy_model(model) is model


def _exported_ops(folder, model):
    blob, _ = TFLiteModelManager(str(folder)).save_as_tflite_enhanced(model, "m.tflite", quantize=False)
    return [op["op_name"] for op in tf.lite.Interpreter(
        model_content=blob, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF
    )._get_ops_details()]


def test_training_export_contains_the_fused_model(tmp_path):
    ops = _exported_ops(tmp_path, create_digit_recognizer_v38())
    assert "ADD" not in ops                               # it adds the branches up


def test_v46_uses_only_operators_of_the_device(tmp_path):
    ops = _exported_ops(tmp_path, create_digit_recognizer_v46())
    assert ops.count("DEPTHWISE_CONV_2D") == 5            # one per block with one, and the head
    assert set(ops) <= {"CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "FULLY_CONNECTED", "SOFTMAX",
                        "SHAPE", "STRIDED_SLICE", "PACK", "RESHAPE"}   # the last four: Flatten
