"""Fusing training branches must not change what a model computes."""

import numpy as np
import pytest
import tensorflow as tf

import config as params
from models._reparam import RepDepthwiseConv2D, deploy_model
from models.digit_recognizer_v38 import create_digit_recognizer_v38
from models.digit_recognizer_v46 import create_digit_recognizer_v46
from models.digit_recognizer_v47 import create_digit_recognizer_v47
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


@pytest.mark.parametrize("create", [create_digit_recognizer_v38, create_digit_recognizer_v46])
def test_fused_model_gives_the_same_output_after_a_reload(tmp_path, create):
    model = _randomize_batchnorm(create())
    model.save(tmp_path / "m.keras")
    fused = deploy_model(tf.keras.models.load_model(tmp_path / "m.keras", compile=False))
    x = RNG.random((8,) + tuple(params.INPUT_SHAPE)).astype("float32")

    np.testing.assert_allclose(fused.predict(x, verbose=0), model.predict(x, verbose=0), atol=1e-5)
    assert fused.count_params() < model.count_params()
    assert deploy_model(fused) is fused


@pytest.mark.parametrize("size", [(16, 10), (15, 9), (16, 9)])
@pytest.mark.parametrize("kernel", [1, 3, 5])
@pytest.mark.parametrize("strides", [1, 2])
def test_depthwise_fusion_at_every_size_and_stride(size, kernel, strides):
    inputs = tf.keras.Input(size + (6,))
    model = _randomize_batchnorm(tf.keras.Model(inputs, RepDepthwiseConv2D(kernel, strides, name="dw")(inputs)))
    x = RNG.random((4,) + size + (6,)).astype("float32")
    np.testing.assert_allclose(deploy_model(model)(x), model(x), atol=1e-5)


def test_v47_is_v46_without_the_branches():
    def layers(model):
        return [(layer.name, tuple(layer.kernel.shape), layer.strides) for layer in model.layers
                if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D))]

    v47 = create_digit_recognizer_v47()
    assert layers(v47) == layers(deploy_model(create_digit_recognizer_v46()))
    assert deploy_model(v47) is v47


def test_a_model_without_branches_is_left_alone():
    model = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(2)])
    assert deploy_model(model) is model


def test_training_export_contains_the_fused_model(tmp_path):
    manager = TFLiteModelManager(str(tmp_path))
    blob, _ = manager.save_as_tflite_enhanced(create_digit_recognizer_v46(), "m.tflite", quantize=False)
    ops = [op["op_name"] for op in tf.lite.Interpreter(
        model_content=blob, experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF
    )._get_ops_details()]
    assert ops.count("DEPTHWISE_CONV_2D") == 5            # one per block with one, and the head
    assert set(ops) <= {"CONV_2D", "DEPTHWISE_CONV_2D", "ADD", "FULLY_CONNECTED", "SOFTMAX",
                        "SHAPE", "STRIDED_SLICE", "PACK", "RESHAPE"}   # the last four: Flatten
