"""Regression test: a uint8 export with a quantized DIV must be detected and rebuilt."""

import numpy as np
import tensorflow as tf

from utils.tflite_div import has_quantized_div, keep_div_in_float


def test_quantized_div_is_detected_and_removed():
    inputs = tf.keras.layers.Input((4,), batch_size=1)
    outputs = tf.keras.layers.Lambda(lambda x: x / (tf.reduce_max(x, axis=1, keepdims=True) + 0.1))(inputs)
    model = tf.keras.Model(inputs, outputs)

    def rep_gen():
        rng = np.random.default_rng(0)
        for _ in range(20):
            yield [rng.random((1, 4)).astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.inference_input_type = converter.inference_output_type = tf.uint8
    plain = converter.convert()

    assert has_quantized_div(plain)
    assert not has_quantized_div(keep_div_in_float(converter, rep_gen, plain))
