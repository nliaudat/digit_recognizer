"""
digit_recognizer_v48_teacher – position-aware teacher for distillation (PC only)
================================================================================
The blocks of v37 with two changes taken from v43:
  - the feature map stays at 8x5 (v37 goes down to 4x3)
  - a global depthwise convolution replaces average pooling, so the position of
    the digit in the crop is kept

  32x20 → Conv 64 → inverted residuals + SE 64 (16x10) → 96, 128, 192 (8x5)
        → 1x1 Conv 512 → depthwise 8x5 → Dense
"""

import tensorflow as tf

import config as params
from models.digit_recognizer_v37_teacher import _inv_res_se

# (output channels, expansion, stride): v37 without its third stride of 2
_BLOCKS = [(64, 4, 2), (64, 4, 1),
           (96, 6, 2), (96, 6, 1), (96, 6, 1),
           (128, 6, 1), (128, 6, 1), (128, 6, 1),
           (192, 6, 1), (192, 6, 1), (192, 6, 1)]


def create_digit_recognizer_v48_teacher():
    inputs = tf.keras.Input(shape=params.INPUT_SHAPE, name='input')
    x = tf.keras.layers.Conv2D(64, 3, padding='same', use_bias=False,
                               kernel_initializer='he_normal', name='entry_conv')(inputs)
    x = tf.keras.layers.BatchNormalization(name='entry_bn')(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name='entry_relu6')(x)

    for i, (out_ch, t, s) in enumerate(_BLOCKS):
        x = _inv_res_se(x, filters_out=out_ch, expand_ratio=t, stride=s, name_prefix=f'ir{i + 1}')

    x = tf.keras.layers.Conv2D(512, 1, use_bias=False, kernel_initializer='he_normal', name='head_conv')(x)
    x = tf.keras.layers.BatchNormalization(name='head_bn')(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name='head_relu6')(x)

    # Global depthwise convolution: one weight per position
    x = tf.keras.layers.DepthwiseConv2D((x.shape[1], x.shape[2]), padding='valid', use_bias=False,
                                        depthwise_initializer='he_normal', name='gdconv')(x)
    x = tf.keras.layers.BatchNormalization(name='gd_bn')(x)
    x = tf.keras.layers.ReLU(max_value=6.0, name='gd_relu6')(x)
    x = tf.keras.layers.Flatten(name='flatten')(x)
    x = tf.keras.layers.Dropout(0.4, name='dropout')(x)

    activation = None if params.USE_LOGITS else 'softmax'
    outputs = tf.keras.layers.Dense(params.NB_CLASSES, activation=activation,
                                    name='logits' if params.USE_LOGITS else 'output')(x)
    return tf.keras.Model(inputs, outputs, name='digit_recognizer_v48_teacher')
