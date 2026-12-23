# models/digit_recognizer_v45.py
"""
digit_recognizer_v45 – v16 backbone with a stretched grey input
===============================================================
Takes the same RGB (or grey) image as v16. Inside the model it converts to
luminance, then stretches each image to [0, 1] with its own min and max.
There is no light/dark inversion: in short comparisons on the 10-class data,
v24's mean-brightness flip scored below a plain stretch.

The contrast stretch contains a DIV, which quantize_espdl.py keeps in float
in the uint8 TFLite export.
"""

import numpy as np
import tensorflow as tf

import config as params
from models.digit_recognizer_v16 import _inv_res


class ContrastStretch(tf.keras.layers.Layer):
    """Per-image min-max stretch of a (B, H, W, C) batch."""

    def __init__(self, min_range=0.01, **kwargs):
        super().__init__(**kwargs)
        self.min_range = min_range     # keeps a flat image from being blown up

    def call(self, inputs):
        low = tf.reduce_min(inputs, axis=[1, 2, 3], keepdims=True)
        high = tf.reduce_max(inputs, axis=[1, 2, 3], keepdims=True)
        return (inputs - low) / tf.maximum(high - low, self.min_range)

    def get_config(self):
        config = super().get_config()
        config.update({'min_range': self.min_range})
        return config


def create_digit_recognizer_v45():
    inputs = tf.keras.Input(shape=params.INPUT_SHAPE, name='input')
    x = inputs

    if params.INPUT_SHAPE[-1] == 3:
        # Fixed BT.601 luminance as a 1x1 convolution (quantizes better than slicing)
        luminance = np.array([0.299, 0.587, 0.114], np.float32).reshape(1, 1, 3, 1)
        x = tf.keras.layers.Conv2D(
            1, (1, 1), use_bias=False, trainable=False,
            kernel_initializer=tf.keras.initializers.Constant(luminance),
            name='luminance',
        )(x)

    x = ContrastStretch(name='contrast_stretch')(x)

    # From here on: v16
    x = tf.keras.layers.Conv2D(
        16, (3, 3), padding='same', kernel_initializer='he_normal',
        use_bias=False, name='entry_conv')(x)
    x = tf.keras.layers.BatchNormalization(name='entry_bn')(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name='entry_relu6')(x)

    # (out_channels, expand_ratio, stride)
    for i, (out_ch, ratio, stride) in enumerate(
            [(24, 4, 2), (24, 4, 1), (40, 4, 2), (40, 6, 1), (56, 6, 1)]):
        x = _inv_res(x, filters_out=out_ch, expand_ratio=ratio, stride=stride,
                     name_prefix=f'ir{i+1}')

    x = tf.keras.layers.Conv2D(
        96, (1, 1), padding='same', kernel_initializer='he_normal',
        use_bias=False, name='head_conv')(x)
    x = tf.keras.layers.BatchNormalization(name='head_bn')(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name='head_relu6')(x)
    x = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name='gap')(x)
    x = tf.keras.layers.Flatten(name='flatten')(x)

    if params.USE_LOGITS:
        outputs = tf.keras.layers.Dense(params.NB_CLASSES, activation=None, name='logits')(x)
    else:
        outputs = tf.keras.layers.Dense(params.NB_CLASSES, activation='softmax', name='output')(x)

    return tf.keras.Model(inputs, outputs, name='digit_recognizer_v45')
