"""
digit_recognizer_v43 – position-aware IoT model (TFLite Micro)
==============================================================
A rotating wheel is read from where the digit sits in the crop. Global average
pooling (v16 and most others) throws that position away. v43 ends with a global
depthwise convolution instead, which keeps one weight per position.

  32x20 → Conv 16 → inverted residuals 24 (16x10) → 40, 48 (8x5)
        → 1x1 Conv 96 → depthwise 8x5 → Dense

TFLite Micro operators after full-integer quantization: CONV_2D,
DEPTHWISE_CONV_2D, ADD, RESHAPE, FULLY_CONNECTED (and SOFTMAX without logits).
ReLU6 is fused. No squeeze-and-excitation, no pooling, no custom operator.
"""

import tensorflow as tf

import config as params
from models._backbone_v16 import _inv_res

# (output channels, expansion, stride)
_BLOCKS = [(24, 3, 2), (24, 3, 1), (40, 4, 2), (40, 4, 1), (48, 4, 1), (48, 4, 1)]


def create_digit_recognizer_v43():
    inputs = tf.keras.Input(shape=params.INPUT_SHAPE, name='input')
    x = tf.keras.layers.Conv2D(16, 3, padding='same', use_bias=False,
                               kernel_initializer='he_normal', name='entry_conv')(inputs)
    x = tf.keras.layers.BatchNormalization(name='entry_bn')(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name='entry_relu6')(x)

    for i, (out_ch, t, s) in enumerate(_BLOCKS):
        x = _inv_res(x, filters_out=out_ch, expand_ratio=t, stride=s, name_prefix=f'ir{i + 1}')

    x = tf.keras.layers.Conv2D(96, 1, use_bias=False, kernel_initializer='he_normal', name='head_conv')(x)
    x = tf.keras.layers.BatchNormalization(name='head_bn')(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name='head_relu6')(x)

    # Global depthwise convolution over the whole feature map
    x = tf.keras.layers.DepthwiseConv2D((x.shape[1], x.shape[2]), padding='valid', use_bias=False,
                                        depthwise_initializer='he_normal', name='gdconv')(x)
    x = tf.keras.layers.BatchNormalization(name='gd_bn')(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name='gd_relu6')(x)
    x = tf.keras.layers.Flatten(name='flatten')(x)
    x = tf.keras.layers.Dropout(0.2, name='dropout')(x)

    activation = None if params.USE_LOGITS else 'softmax'
    outputs = tf.keras.layers.Dense(params.NB_CLASSES, activation=activation,
                                    name='logits' if params.USE_LOGITS else 'output')(x)
    return tf.keras.Model(inputs, outputs, name='digit_recognizer_v43')
