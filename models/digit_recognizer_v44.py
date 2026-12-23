"""
digit_recognizer_v44 – large 100-class model for a computer (not for ESP32)
===========================================================================
Residual network with squeeze-and-excitation and SiLU. Like v43 it keeps the
position in the crop: the 8x5 feature map is flattened, not average-pooled,
because neighbouring classes (5.5 / 5.6) differ only by a vertical offset.

  32x20 → stage 64 (32x20) → stage 128 (16x10) → stage 256 (8x5)
        → 1x1 Conv 128 → Flatten → Dense 512 → Dense
"""

import tensorflow as tf

import config as params

# (channels, blocks, stride of the first block)
_STAGES = [(64, 2, 1), (128, 3, 2), (256, 4, 2)]


def _conv_bn(x, filters, kernel, stride, name):
    x = tf.keras.layers.Conv2D(filters, kernel, strides=stride, padding='same', use_bias=False,
                               kernel_initializer='he_normal', name=f'{name}_conv')(x)
    return tf.keras.layers.BatchNormalization(name=f'{name}_bn')(x)


def _block(x, filters, stride, name):
    shortcut = x
    y = _conv_bn(x, filters, 3, stride, f'{name}_a')
    y = tf.keras.layers.Activation('swish', name=f'{name}_act_a')(y)
    y = _conv_bn(y, filters, 3, 1, f'{name}_b')
    se = tf.keras.layers.GlobalAveragePooling2D(keepdims=True, name=f'{name}_se_pool')(y)
    se = tf.keras.layers.Conv2D(filters // 8, 1, activation='swish', name=f'{name}_se_down')(se)
    se = tf.keras.layers.Conv2D(filters, 1, activation='sigmoid', name=f'{name}_se_up')(se)
    y = tf.keras.layers.Multiply(name=f'{name}_se_scale')([y, se])
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = _conv_bn(shortcut, filters, 1, stride, f'{name}_short')
    y = tf.keras.layers.Add(name=f'{name}_add')([shortcut, y])
    return tf.keras.layers.Activation('swish', name=f'{name}_act_out')(y)


def create_digit_recognizer_v44():
    inputs = tf.keras.Input(shape=params.INPUT_SHAPE, name='input')
    x = _conv_bn(inputs, 64, 3, 1, 'stem')
    x = tf.keras.layers.Activation('swish', name='stem_act')(x)

    for s, (filters, blocks, stride) in enumerate(_STAGES):
        for b in range(blocks):
            x = _block(x, filters, stride if b == 0 else 1, f's{s + 1}b{b + 1}')

    x = _conv_bn(x, 128, 1, 1, 'head')
    x = tf.keras.layers.Activation('swish', name='head_act')(x)
    x = tf.keras.layers.Flatten(name='flatten')(x)
    x = tf.keras.layers.Dense(512, activation='swish', name='fc')(x)
    x = tf.keras.layers.Dropout(0.4, name='dropout')(x)

    activation = None if params.USE_LOGITS else 'softmax'
    outputs = tf.keras.layers.Dense(params.NB_CLASSES, activation=activation,
                                    name='logits' if params.USE_LOGITS else 'output')(x)
    return tf.keras.Model(inputs, outputs, name='digit_recognizer_v44')
